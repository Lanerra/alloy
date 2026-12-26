"""Isolated FP32 no-tape delta-field inference with chunked UT/WY prefill.

Raw carried state is [B,H,M,D]; only reads and the final state are stored.
- Short sequences / decode (T < 2 * chunk_size or chunk_size is None) run the
  optimized serial kernel with hoisted alpha = g/norm, 3-op SHRINK=2, runtime T,
  and FMA enabled.
- Long prompt prefill (T >= 2 * chunk_size) runs the no-tape UT/WY parallel
  prefill with initial_state support across chunks.
- Optional in_place=True updates a contiguous initial_state in place to avoid
  per-step allocation churn during CUDA-graph decoding.
No backward implementation is supplied; imports do not initialize accelerators.
"""
import torch
import triton
import triton.language as tl

VERSION = "stateful_no_tape_fp32_int64_v3"


@triton.jit(do_not_specialize=['T'])
def _stateful_forward(K, Q, V, G, Tau, Initial, Y, Final, T,
                      M: tl.constexpr, D: tl.constexpr,
                      H: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                      HAS_INITIAL: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    head = bh % H
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    state_offset = (bh * M + mi[:, None]) * D + di[None, :]
    threshold = tl.load(Tau + head * (M - 1) + mi - 1,
                        mask=(mi > 0) & (mi < M), other=0.)
    if HAS_INITIAL:
        state = tl.load(Initial + state_offset, mask=mask, other=0.)
    else:
        state = tl.full((BM, BD), 0., tl.float32)
    for tick in range(T):
        tick64 = tl.cast(tick, tl.int64)
        q = tl.load(Q + (bh * T64 + tick64) * M + mi, mi < M, other=0.)
        detail = state - tl.minimum(tl.maximum(state, -threshold[:, None]), threshold[:, None])
        visible = tl.where(mi[:, None] == 0, state, detail)
        y = tl.sum(q[:, None] * visible, 0)
        tl.store(Y + (bh * T64 + tick64) * D + di, y, di < D)
        k = tl.load(K + (bh * T64 + tick64) * M + mi, mi < M, other=0.)
        v = tl.load(V + (bh * T64 + tick64) * D + di, di < D, other=0.)
        gate = tl.load(G + bh * T64 + tick64)
        norm = tl.maximum(tl.sum(k * k, 0), 1.1754943508222875e-38)
        error = v - tl.sum(k[:, None] * state, 0)
        alpha = gate / norm
        alpha_k = alpha * k
        state = state + alpha_k[:, None] * error[None, :]
    tl.store(Final + state_offset, state, mask=mask)


def _validate_inputs(key, query, value, gate, tau, initial_state, block_d, num_warps,
                     chunk_size, in_place):
    named = [("key", key), ("query", query), ("value", value),
             ("gate", gate), ("tau", tau)]
    if initial_state is not None:
        named.append(("initial_state", initial_state))
    for name, tensor in named:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch tensor")
    if key.ndim != 4 or value.ndim != 4:
        raise ValueError("key/query and value must have rank4 shapes")
    b, h, t, m = key.shape
    d = value.shape[-1]
    if (query.shape != key.shape or value.shape[:3] != (b, h, t)
            or gate.shape != (b, h, t) or tau.shape != (h, m - 1)):
        raise ValueError("inconsistent field input shapes")
    if b < 1 or h < 1 or t < 0 or not 2 <= m <= 64 or not 1 <= d <= 128:
        raise ValueError("admitted shape requires B,H>=1,T>=0,2<=M<=64,1<=D<=128")
    if initial_state is not None and initial_state.shape != (b, h, m, d):
        raise ValueError("initial_state shape must be [B,H,M,D]")
    if type(block_d) is not int or block_d < 1 or block_d > 128 or block_d & (block_d - 1):
        raise ValueError("block_d must be a power-of-two integer in [1,128]")
    if type(num_warps) is not int or num_warps not in (1, 2, 4, 8):
        raise ValueError("num_warps must be an integer in {1,2,4,8}")
    if chunk_size is not None and (type(chunk_size) is not int or not 1 <= chunk_size <= 64):
        raise ValueError("chunk_size must be None or an integer in [1,64]")
    if type(in_place) is not bool:
        raise ValueError("in_place must be a bool")
    if in_place:
        if initial_state is None:
            raise ValueError("in_place=True requires a non-None initial_state")
        if not initial_state.is_contiguous():
            raise ValueError("in_place=True requires a contiguous initial_state")
    # Inspect the caller's mode BEFORE entering our internal no_grad context.
    if torch.is_grad_enabled() and any(tensor.requires_grad for _, tensor in named):
        raise RuntimeError("stateful delta is inference-only; use torch.no_grad() "
                           "when inputs require grad (no backward is implemented)")
    if any(tensor.dtype != torch.float32 or tensor.device != key.device
           or tensor.device.type != "cuda" for _, tensor in named):
        raise ValueError("all inputs and initial_state must be FP32 on the same CUDA device")
    return b, h, t, m, d


def fused_delta_stateful(key, query, value, gate, tau, initial_state=None, *,
                         block_d=32, num_warps=4, chunk_size=32, in_place=False):
    """Return (reads[B,H,T,D], raw_final_state[B,H,M,D]), without a tick tape.

    Uses chunked UT/WY parallel prefill when chunk_size is set and
    T >= 2 * chunk_size, and the optimized serial kernel for short decode ticks.
    When in_place=True, updates contiguous initial_state directly without
    allocating a new state tensor.
    """
    b, h, t, m, d = _validate_inputs(
        key, query, value, gate, tau, initial_state, block_d, num_warps,
        chunk_size, in_place)
    with torch.no_grad():
        reads = torch.empty((b, h, t, d), device=key.device, dtype=torch.float32)
        if in_place:
            final_state = initial_state
        else:
            final_state = torch.empty((b, h, m, d), device=key.device, dtype=torch.float32)
        if t == 0:
            if not in_place:
                if initial_state is None:
                    final_state.zero_()
                else:
                    final_state.copy_(initial_state)
            return reads, final_state
        key, query, value, gate, tau = (
            tensor.contiguous() for tensor in (key, query, value, gate, tau))
        initial = final_state if initial_state is None else (
            initial_state if in_place else initial_state.contiguous())

        use_chunked = chunk_size is not None and t >= 2 * chunk_size
        with torch.cuda.device(key.device):
            if use_chunked:
                from . import chunked
                prefill_bd = min(64, max(16, block_d))
                nc = triton.cdiv(t, chunk_size)
                nt = triton.cdiv(d, prefill_bd)
                bm = max(16, triton.next_power_of_2(m))
                bc = max(16, triton.next_power_of_2(chunk_size))
                chunked._check_grid_x(b * h, 'boundary grid.x')
                wu_grid = chunked._chunk_grid(b * h, nc)
                local_grid = chunked._chunk_grid(b * h, nc, nt)
                options = dict(device=key.device, dtype=torch.float32)
                starts = torch.empty((b * h, nc, m, d), **options)
                w = torch.empty((b * h, nc, chunk_size, m), **options)
                writes = torch.empty((b * h, nc, chunk_size, d), **options)
                warps = max(num_warps, chunked._warps(bm, prefill_bd))
                chunked._prepare_wu[wu_grid](
                    key, value, gate, w, writes, T=t, NC=nc,
                    M=m, D=d, C=chunk_size, NT=nt, BM=bm, BD=prefill_bd, BC=bc,
                    num_warps=chunked._warps(bc, max(bm, prefill_bd)),
                    enable_fp_fusion=True)
                chunked._boundary_forward[(b * h, nt)](
                    key, w, writes, starts, initial, final_state, T=t, NC=nc,
                    M=m, D=d, C=chunk_size, BM=bm, BD=prefill_bd, BC=bc,
                    HAS_INITIAL=initial_state is not None, WRITE_FINAL=True,
                    num_warps=warps, enable_fp_fusion=True)
                chunked._local_forward[local_grid](
                    key, query, writes, tau, starts, reads, starts, T=t, NC=nc,
                    M=m, D=d, H=h, C=chunk_size, BM=bm, BD=prefill_bd,
                    SAVE_STATES=False, num_warps=warps, enable_fp_fusion=True)
            else:
                bm = triton.next_power_of_2(m)
                warps = max(num_warps, 8 if bm * block_d >= 4096 else 4)
                _stateful_forward[(b * h, triton.cdiv(d, block_d))](
                    key, query, value, gate, tau, initial, reads, final_state,
                    T=t, M=m, D=d, H=h, BM=bm, BD=block_d,
                    HAS_INITIAL=initial_state is not None, num_warps=warps,
                    enable_fp_fusion=True)
        return reads, final_state


def fused_delta_step(key, query, value, gate, tau, state=None, **config):
    """One tick: K/Q[B,H,M], V[B,H,D], G[B,H] -> (read[B,H,D], state).

    tau and raw carried state follow fused_delta_stateful. Keyword configuration
    (including block_d=32, num_warps=4, in_place=False) is forwarded.
    """
    for name, tensor, rank in (("key", key, 3), ("query", query, 3),
                               ("value", value, 3), ("gate", gate, 2)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch tensor")
        if tensor.ndim != rank:
            raise ValueError(f"step {name} must have rank{rank} shape")
    reads, final_state = fused_delta_stateful(
        key.unsqueeze(2), query.unsqueeze(2), value.unsqueeze(2),
        gate.unsqueeze(2), tau, state, **config)
    return reads.squeeze(2), final_state
