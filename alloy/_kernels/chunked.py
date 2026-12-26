"""Optimized UT/WY chunk pipeline for the FP32 read-before-write delta memory.

Key algorithmic and kernel upgrades over v1:
- Fused GEMM _prepare_wu via exact block-doubling triangular inversion of
  (I + tril(diag(alpha) K K^T, -1)), computing W and all D-tiles of U once per
  chunk without serial C-step reductions or redundant K/G reloads.
- _boundary_forward overwrites U in-place with writes = U - W @ S_0 (zero extra
  memory); _local_forward steps S_{i+1} = S_i + k_i writes_i^T using 3-op
  SHRINK=2 (eliminating V/G loads, 2 cross-warp reductions, and BM*BD divides).
- Forward-only exact Residual identity in _forward_summary eliminates full-tape
  States reads (in chunked.py) and Scratch/LANES serialization (in recompute).
- Flattened gridDim.x chunk indexing (immune to CUDA gridDim.y <= 65,535 limit),
  torch.cuda.device guard, dy dtype/device guard, consistent tail-tick guards,
  runtime T/NC/B/N/INNER, enable_fp_fusion=True (IEEE FP32 dots, never TF32),
  NT==1 zero-partial fast path, and two-stage deterministic _reduce_tau.
"""
import torch
import triton
import triton.language as tl

VERSION = 'ut_wy_chunk_full_adjoint_v2'
_MAX_GRID_X = (1 << 31) - 1


def _chunk_grid(bh, nc, nt=None):
    total = bh * nc
    if total > _MAX_GRID_X:
        raise ValueError(f'chunk grid.x {total} exceeds CUDA limit {_MAX_GRID_X}')
    return (total,) if nt is None else (total, nt)


def _check_grid_x(n, label='grid.x'):
    if n > _MAX_GRID_X:
        raise ValueError(f'{label} {n} exceeds CUDA limit {_MAX_GRID_X}')


def _warps(bm, bd):
    return 8 if bm * bd >= 4096 else 4


def _prepare_dy(dy, value):
    if not isinstance(dy, torch.Tensor):
        raise TypeError('dy must be a tensor')
    if dy.shape != value.shape:
        raise ValueError('dy shape must match value shape')
    if dy.device != value.device:
        raise ValueError('dy must be on the same CUDA device as inputs')
    if not dy.is_floating_point():
        raise ValueError('dy must be a floating-point tensor')
    if dy.dtype != torch.float32:
        dy = dy.to(dtype=torch.float32)
    return dy.contiguous()


@triton.jit(do_not_specialize=['T', 'NC'])
def _prepare_wu(K, V, G, W, U, T, NC,
                M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                BC: tl.constexpr):
    """Fused GEMM W/U preparation via exact block-doubling triangular inverse."""
    pid = tl.program_id(0).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64
    ci = tl.arange(0, BC)
    mi = tl.arange(0, BM)
    tick = chunk * C + ci
    valid = (ci < C) & (tick < T64)

    k = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :],
                valid[:, None] & (mi[None, :] < M), other=0.)
    g = tl.load(G + bh * T64 + tick, valid, other=0.)
    norm = tl.maximum(tl.sum(k * k, axis=1), 1.1754943508222875e-38)
    alpha = tl.where(valid, g / norm, 0.)
    ak = alpha[:, None] * k

    if C > 1:
        gram = tl.dot(k, tl.trans(k), input_precision='ieee')
        is_lower = ci[:, None] > ci[None, :]
        A = tl.where(is_lower, alpha[:, None] * gram, 0.)
        # Exact block-doubling inversion of (I + A):
        # M^{(k+1)} = M^{(k)} - M^{(k)} B_{2^k} M^{(k)} keeps all intermediates O(1).
        eye = tl.where(ci[:, None] == ci[None, :], 1., 0.)
        mask1 = (ci[:, None] == ci[None, :] + 1) & ((ci[:, None] & 1) == 1)
        tinv = eye - tl.where(mask1, A, 0.)
        if C > 2:
            mask2 = ((ci[:, None] // 2) == (ci[None, :] // 2) + 1) & (((ci[:, None] // 2) & 1) == 1)
            B2 = tl.where(mask2, A, 0.)
            tinv = tinv - tl.dot(tinv, tl.dot(B2, tinv, input_precision='ieee'), input_precision='ieee')
        if C > 4:
            mask4 = ((ci[:, None] // 4) == (ci[None, :] // 4) + 1) & (((ci[:, None] // 4) & 1) == 1)
            B4 = tl.where(mask4, A, 0.)
            tinv = tinv - tl.dot(tinv, tl.dot(B4, tinv, input_precision='ieee'), input_precision='ieee')
        if C > 8:
            mask8 = ((ci[:, None] // 8) == (ci[None, :] // 8) + 1) & (((ci[:, None] // 8) & 1) == 1)
            B8 = tl.where(mask8, A, 0.)
            tinv = tinv - tl.dot(tinv, tl.dot(B8, tinv, input_precision='ieee'), input_precision='ieee')
        if C > 16:
            mask16 = ((ci[:, None] // 16) == (ci[None, :] // 16) + 1) & (((ci[:, None] // 16) & 1) == 1)
            B16 = tl.where(mask16, A, 0.)
            tinv = tinv - tl.dot(tinv, tl.dot(B16, tinv, input_precision='ieee'), input_precision='ieee')
        if C > 32:
            mask32 = ((ci[:, None] // 32) == (ci[None, :] // 32) + 1) & (((ci[:, None] // 32) & 1) == 1)
            B32 = tl.where(mask32, A, 0.)
            tinv = tinv - tl.dot(tinv, tl.dot(B32, tinv, input_precision='ieee'), input_precision='ieee')
        w = tl.dot(tinv, ak, input_precision='ieee')
    else:
        w = ak

    tl.store(W + ((bh * NC64 + chunk) * C + ci[:, None]) * M + mi[None, :],
             w, valid[:, None] & (mi[None, :] < M))

    for tile in tl.static_range(NT):
        di = tile * BD + tl.arange(0, BD)
        dmask = di[None, :] < D
        v = tl.load(V + (bh * T64 + tick[:, None]) * D + di[None, :],
                    valid[:, None] & dmask, other=0.)
        av = alpha[:, None] * v
        if C > 1:
            u = tl.dot(tinv, av, input_precision='ieee')
        else:
            u = av
        tl.store(U + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :],
                 u, valid[:, None] & dmask)


@triton.jit(do_not_specialize=['T', 'NC'])
def _boundary_forward(K, W, U, Starts, Initial, Final, T, NC,
                      M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                      BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
                      HAS_INITIAL: tl.constexpr, WRITE_FINAL: tl.constexpr):
    """Serial chunk-boundary scan; overwrites U in-place with writes = U - W @ S_0."""
    bh = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    ci = tl.arange(0, BC)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    state_offset = (bh * M + mi[:, None]) * D + di[None, :]
    if HAS_INITIAL:
        state = tl.load(Initial + state_offset, mask, other=0.)
    else:
        state = tl.full((BM, BD), 0., tl.float32)
    for chunk in range(NC):
        chunk64 = tl.cast(chunk, tl.int64)
        tl.store(Starts + ((bh * NC64 + chunk64) * M + mi[:, None]) * D + di[None, :], state, mask)
        tick = chunk64 * C + ci
        valid = (ci < C) & (tick < T64)
        k = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :],
                    valid[:, None] & (mi[None, :] < M), other=0.)
        w = tl.load(W + ((bh * NC64 + chunk64) * C + ci[:, None]) * M + mi[None, :],
                    valid[:, None] & (mi[None, :] < M), other=0.)
        u_ptr = U + ((bh * NC64 + chunk64) * C + ci[:, None]) * D + di[None, :]
        u_mask = valid[:, None] & (di[None, :] < D)
        u = tl.load(u_ptr, u_mask, other=0.)
        writes = u - tl.dot(w, state, input_precision='ieee')
        tl.store(u_ptr, writes, u_mask)
        state = state + tl.dot(tl.trans(k), writes, input_precision='ieee')
    if WRITE_FINAL:
        tl.store(Final + state_offset, state, mask)


@triton.jit(do_not_specialize=['T', 'NC'])
def _local_forward(K, Q, Writes, Tau, Starts, Y, States, T, NC,
                   M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                   C: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                   SAVE_STATES: tl.constexpr):
    """Parallel local read/update using precomputed writes = U - W @ S_0 and SHRINK=2."""
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64
    head = bh % H
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    threshold = tl.load(Tau + head * (M - 1) + mi - 1, (mi > 0) & (mi < M), other=0.)
    state = tl.load(Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    for local in range(C):
        tick = chunk * C + local
        if tick < T64:
            if SAVE_STATES:
                tl.store(States + ((bh * T64 + tick) * M + mi[:, None]) * D + di[None, :], state, mask)
            q = tl.load(Q + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            detail = state - tl.minimum(tl.maximum(state, -threshold[:, None]), threshold[:, None])
            visible = tl.where(mi[:, None] == 0, state, detail)
            y = tl.sum(q[:, None] * visible, 0)
            tl.store(Y + (bh * T64 + tick) * D + di, y, di < D)
            k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            write = tl.load(Writes + ((bh * NC64 + chunk) * C + local) * D + di, di < D, other=0.)
            state = state + k[:, None] * write[None, :]


@triton.jit(do_not_specialize=['T', 'NC'])
def _forward_summary(K, Q, W, Writes, Tau, Starts, DY, Residual, T, NC,
                     M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                     C: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                     BC: tl.constexpr):
    """Forward-only exact chunk residual summary without state tape or Scratch.

    Uses Residual_c = H_{L-1} - W_c^T (K_c H_{L-1}) + sum_{j=0}^{L-1} w_j (k_j^T H_j),
    where H_j = sum_{i=0}^j active_i * (q_i dy_i^T) and S_{i+1} = S_i + k_i writes_i^T.
    """
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64
    head = bh % H
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    threshold = tl.load(Tau + head * (M - 1) + mi - 1, (mi > 0) & (mi < M), other=0.)
    state = tl.load(Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    H_acc = tl.full((BM, BD), 0., tl.float32)
    corr = tl.full((BM, BD), 0., tl.float32)
    for local in range(C):
        tick = chunk * C + local
        if tick < T64:
            q = tl.load(Q + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            w = tl.load(W + ((bh * NC64 + chunk) * C + local) * M + mi, mi < M, other=0.)
            dy = tl.load(DY + (bh * T64 + tick) * D + di, di < D, other=0.)
            write = tl.load(Writes + ((bh * NC64 + chunk) * C + local) * D + di, di < D, other=0.)
            active = (mi[:, None] == 0) | (tl.abs(state) > threshold[:, None])
            H_acc = H_acc + tl.where(active, q[:, None] * dy[None, :], 0.)
            kH = tl.sum(k[:, None] * H_acc, 0)
            corr = corr + w[:, None] * kH[None, :]
            state = state + k[:, None] * write[None, :]
    ci = tl.arange(0, BC)
    tick_c = chunk * C + ci
    valid = (ci < C) & (tick_c < T64)
    k_c = tl.load(K + (bh * T64 + tick_c[:, None]) * M + mi[None, :],
                  valid[:, None] & (mi[None, :] < M), other=0.)
    w_c = tl.load(W + ((bh * NC64 + chunk) * C + ci[:, None]) * M + mi[None, :],
                  valid[:, None] & (mi[None, :] < M), other=0.)
    projected = tl.dot(k_c, H_acc, input_precision='ieee')
    residual = H_acc + corr - tl.dot(tl.trans(w_c), projected, input_precision='ieee')
    tl.store(Residual + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], residual, mask)


@triton.jit(do_not_specialize=['T', 'NC'])
def _boundary_backward(K, W, Residual, Terminals, T, NC,
                       M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                       BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    ci = tl.arange(0, BC)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    adjoint = tl.full((BM, BD), 0., tl.float32)
    for reverse in range(NC):
        chunk = NC64 - 1 - tl.cast(reverse, tl.int64)
        offset = ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :]
        tl.store(Terminals + offset, adjoint, mask)
        residual = tl.load(Residual + offset, mask, other=0.)
        tick = chunk * C + ci
        valid = (ci < C) & (tick < T64)
        k = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :],
                    valid[:, None] & (mi[None, :] < M), other=0.)
        w = tl.load(W + ((bh * NC64 + chunk) * C + ci[:, None]) * M + mi[None, :],
                    valid[:, None] & (mi[None, :] < M), other=0.)
        # P.T lambda = lambda - W.T (K lambda), not K.T (W lambda).
        projected = tl.dot(k, adjoint, input_precision='ieee')
        adjoint = adjoint - tl.dot(tl.trans(w), projected, input_precision='ieee') + residual


@triton.jit(do_not_specialize=['T', 'NC'])
def _local_backward(K, Q, V, G, Tau, States, DY, Terminals,
                    DKPartial, DQPartial, DV, DGPartial, DTauPartial, T, NC,
                    M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                    C: tl.constexpr, NT: tl.constexpr,
                    BM: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64
    head = bh % H
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    threshold = tl.load(Tau + head * (M - 1) + mi - 1, (mi > 0) & (mi < M), other=0.)
    adjoint = tl.load(Terminals + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    dtau = tl.full((BM,), 0., tl.float32)
    for reverse in range(C):
        tick = chunk * C + C - 1 - reverse
        if tick < T64:
            state = tl.load(States + ((bh * T64 + tick) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
            k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            q = tl.load(Q + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            v = tl.load(V + (bh * T64 + tick) * D + di, di < D, other=0.)
            g = tl.load(G + bh * T64 + tick)
            dy = tl.load(DY + (bh * T64 + tick) * D + di, di < D, other=0.)
            raw_norm = tl.sum(k * k, 0)
            norm = tl.maximum(raw_norm, 1.1754943508222875e-38)
            inv_norm = 1.0 / norm
            alpha = g * inv_norm
            error = v - tl.sum(k[:, None] * state, 0)
            adj_k = tl.sum(adjoint * k[:, None], 0)
            u = alpha * adj_k
            z = tl.sum(adj_k * error, 0)
            dn = tl.where(raw_norm >= 1.1754943508222875e-38, -alpha * z * inv_norm, 0.)
            a_err = alpha * error
            dk = tl.sum(adjoint * a_err[None, :] - state * u[None, :], 1) + 2.0 * k * dn
            dg = z * inv_norm
            abs_state = tl.abs(state)
            active = (mi[:, None] == 0) | (abs_state > threshold[:, None])
            sign = tl.where(state > 0, 1., tl.where(state < 0, -1., 0.))
            detail = state - tl.minimum(tl.maximum(state, -threshold[:, None]), threshold[:, None])
            visible = tl.where(mi[:, None] == 0, state, detail)
            dq = tl.sum(visible * dy[None, :], 1)
            active_dy = tl.where(active, dy[None, :], 0.)
            dtau = dtau - q * tl.sum(sign * active_dy, 1)
            source = q[:, None] * active_dy
            row = (bh * NT + tile) * T64 + tick
            tl.store(DKPartial + row * M + mi, dk, mi < M)
            tl.store(DQPartial + row * M + mi, dq, mi < M)
            tl.store(DV + (bh * T64 + tick) * D + di, u, di < D)
            tl.store(DGPartial + row, dg)
            adjoint = adjoint - k[:, None] * u[None, :] + source
    tl.store(DTauPartial + ((bh * NT + tile) * NC64 + chunk) * (M - 1) + mi - 1,
             dtau, (mi > 0) & (mi < M))


@triton.jit(do_not_specialize=['N', 'INNER'])
def _reduce_tiles(Partial, Out, N, INNER,
                  NT: tl.constexpr, BLOCK: tl.constexpr):
    N64 = tl.cast(N, tl.int64)
    INNER64 = tl.cast(INNER, tl.int64)
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    bh = index // INNER64
    inner = index % INNER64
    total = tl.full((BLOCK,), 0., tl.float32)
    for tile in tl.static_range(NT):
        total = total + tl.load(Partial + (bh * NT + tile) * INNER64 + inner, index < N64, other=0.)
    tl.store(Out + index, total, index < N64)


@triton.jit(do_not_specialize=['NC', 'NC_BLOCKS'])
def _reduce_tau_stage1(Partial, Mid, NC, NC_BLOCKS,
                       DETAILS: tl.constexpr, BLOCK_C: tl.constexpr,
                       BD_TAU: tl.constexpr):
    """Deterministic stage-1 chunk-block reduction: [BH*NT, NC, DETAILS] -> [BH*NT, NC_BLOCKS, DETAILS]."""
    pid = tl.program_id(0).to(tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    NB64 = tl.cast(NC_BLOCKS, tl.int64)
    bht = pid // NB64
    block_c = pid % NB64
    ci = block_c * BLOCK_C + tl.arange(0, BLOCK_C)
    di = tl.arange(0, BD_TAU)
    vals = tl.load(Partial + (bht * NC64 + ci[:, None]) * DETAILS + di[None, :],
                   (ci[:, None] < NC64) & (di[None, :] < DETAILS), other=0.)
    acc = tl.sum(vals, axis=0)
    tl.store(Mid + (bht * NB64 + block_c) * DETAILS + di, acc, di < DETAILS)


@triton.jit(do_not_specialize=['B', 'R_PER_BH'])
def _reduce_tau_stage2(Mid, Out, B, R_PER_BH,
                       H: tl.constexpr, DETAILS: tl.constexpr,
                       BLOCK_R: tl.constexpr, BD_TAU: tl.constexpr):
    """Deterministic stage-2 head reduction: [B, H, R_PER_BH, DETAILS] -> [H, DETAILS]."""
    head = tl.program_id(0).to(tl.int64)
    di = tl.arange(0, BD_TAU)
    R64 = tl.cast(R_PER_BH, tl.int64)
    acc = tl.full((BD_TAU,), 0., tl.float32)
    r_blocks = (R_PER_BH + BLOCK_R - 1) // BLOCK_R
    for batch in range(B):
        batch64 = tl.cast(batch, tl.int64)
        base = (batch64 * H + head) * R64
        for rb in range(r_blocks):
            ri = tl.cast(rb, tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
            vals = tl.load(Mid + (base + ri[:, None]) * DETAILS + di[None, :],
                           (ri[:, None] < R64) & (di[None, :] < DETAILS), other=0.)
            acc = acc + tl.sum(vals, axis=0)
    tl.store(Out + head * DETAILS + di, acc, di < DETAILS)


def _reduce_tau_deterministic(dtp, dtau, b, h, nt, nc, details, *, enable_fp_fusion=True):
    block_c = 64
    nc_blocks = triton.cdiv(nc, block_c)
    bd_tau = max(16, triton.next_power_of_2(details))
    mid = torch.empty((b, h, nt * nc_blocks, details), device=dtp.device, dtype=torch.float32)
    stage1_grid = b * h * nt * nc_blocks
    _check_grid_x(stage1_grid, 'reduce_tau stage1 grid.x')
    _reduce_tau_stage1[(stage1_grid,)](
        dtp, mid, NC=nc, NC_BLOCKS=nc_blocks,
        DETAILS=details, BLOCK_C=block_c, BD_TAU=bd_tau,
        num_warps=4, enable_fp_fusion=enable_fp_fusion)
    _reduce_tau_stage2[(h,)](
        mid, dtau, B=b, R_PER_BH=nt * nc_blocks,
        H=h, DETAILS=details, BLOCK_R=32, BD_TAU=bd_tau,
        num_warps=4, enable_fp_fusion=enable_fp_fusion)


class _ChunkedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, query, value, gate, tau, chunk_size, block_d):
        b, h, t, m = key.shape
        d = value.shape[-1]
        nc, nt = triton.cdiv(t, chunk_size), triton.cdiv(d, block_d)
        bm = max(16, triton.next_power_of_2(m))
        bc = max(16, triton.next_power_of_2(chunk_size))
        _check_grid_x(b * h, 'boundary grid.x')
        wu_grid = _chunk_grid(b * h, nc)
        local_grid = _chunk_grid(b * h, nc, nt)
        options = dict(device=key.device, dtype=torch.float32)
        y = torch.empty((b, h, t, d), **options)
        states = torch.empty((b, h, t, m, d), **options)
        starts = torch.empty((b * h, nc, m, d), **options)
        w = torch.empty((b * h, nc, chunk_size, m), **options)
        writes = torch.empty((b * h, nc, chunk_size, d), **options)
        warps = _warps(bm, block_d)
        launch = dict(num_warps=warps, enable_fp_fusion=True)
        with torch.cuda.device(key.device):
            _prepare_wu[wu_grid](
                key, value, gate, w, writes, T=t, NC=nc,
                M=m, D=d, C=chunk_size, NT=nt, BM=bm, BD=block_d, BC=bc,
                num_warps=_warps(bc, max(bm, block_d)), enable_fp_fusion=True)
            _boundary_forward[(b * h, nt)](
                key, w, writes, starts, starts, starts, T=t, NC=nc,
                M=m, D=d, C=chunk_size, BM=bm, BD=block_d, BC=bc,
                HAS_INITIAL=False, WRITE_FINAL=False, **launch)
            _local_forward[local_grid](
                key, query, writes, tau, starts, y, states, T=t, NC=nc,
                M=m, D=d, H=h, C=chunk_size, BM=bm, BD=block_d,
                SAVE_STATES=True, **launch)
        ctx.save_for_backward(key, query, value, gate, tau, states, starts, w, writes)
        ctx.chunk_size = chunk_size
        ctx.block_d = block_d
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        key, query, value, gate, tau, states, starts, w, writes = ctx.saved_tensors
        dy = _prepare_dy(dy, value)
        b, h, t, m = key.shape
        d = value.shape[-1]
        c, bd = ctx.chunk_size, ctx.block_d
        nc, nt = triton.cdiv(t, c), triton.cdiv(d, bd)
        bm, bc = max(16, triton.next_power_of_2(m)), max(16, triton.next_power_of_2(c))
        _check_grid_x(b * h, 'boundary grid.x')
        local_grid = _chunk_grid(b * h, nc, nt)
        options = dict(device=key.device, dtype=torch.float32)
        residual = torch.empty((b * h, nc, m, d), **options)
        terminals = torch.empty_like(residual)
        dk, dq, dv, dg, dtau = [torch.empty_like(x) for x in (key, query, value, gate, tau)]
        if nt == 1:
            dkp, dqp, dgp = dk, dq, dg
        else:
            dkp = torch.empty((b * h, nt, t, m), **options)
            dqp = torch.empty_like(dkp)
            dgp = torch.empty((b * h, nt, t), **options)
        dtp = torch.empty((b * h, nt, nc, m - 1), **options)
        warps = _warps(bm, bd)
        launch = dict(num_warps=warps, enable_fp_fusion=True)
        with torch.cuda.device(key.device):
            _forward_summary[local_grid](
                key, query, w, writes, tau, starts, dy, residual, T=t, NC=nc,
                M=m, D=d, H=h, C=c, BM=bm, BD=bd, BC=bc, **launch)
            _boundary_backward[(b * h, nt)](
                key, w, residual, terminals, T=t, NC=nc,
                M=m, D=d, C=c, BM=bm, BD=bd, BC=bc, **launch)
            del residual
            _local_backward[local_grid](
                key, query, value, gate, tau, states, dy, terminals,
                dkp, dqp, dv, dgp, dtp, T=t, NC=nc,
                M=m, D=d, H=h, C=c, NT=nt, BM=bm, BD=bd, **launch)
            if nt > 1:
                for partial, out, inner in ((dkp, dk, t * m), (dqp, dq, t * m), (dgp, dg, t)):
                    grid_n = triton.cdiv(b * h * inner, 128)
                    _check_grid_x(grid_n, 'reduce_tiles grid.x')
                    _reduce_tiles[(grid_n,)](
                        partial, out, N=b * h * inner, INNER=inner, NT=nt, BLOCK=128,
                        num_warps=4, enable_fp_fusion=True)
            _reduce_tau_deterministic(dtp, dtau, b, h, nt, nc, m - 1, enable_fp_fusion=True)
        return dk, dq, dv, dg, dtau, None, None


def fused_delta_read(key, query, value, gate, tau, *, chunk_size=32, block_d=32):
    """Read [B,H,T,D], with complete first-order gradients to five FP32 inputs.

    K/Q [B,H,T,M], V [B,H,T,D], gate [B,H,T], tau [H,M-1]. All inputs
    share one CUDA device. Noncontiguous inputs are copied. Keys must satisfy
    the producer norm-squared >= 1/2 contract; inputs are finite and thresholds
    nonnegative. Chunk sizes 1..64 and D tiles 16/32/64 are execution choices.
    """
    if type(chunk_size) is not int or not 1 <= chunk_size <= 64:
        raise ValueError('chunk_size must be an integer in [1,64]')
    if type(block_d) is not int or block_d not in (16, 32, 64):
        raise ValueError('block_d must be 16, 32, or 64')
    inputs = (key, query, value, gate, tau)
    if any(not isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError('all field inputs must be tensors')
    if key.ndim != 4 or query.ndim != 4 or value.ndim != 4 or gate.ndim != 3 or tau.ndim != 2:
        raise ValueError('K/Q/V must have rank4, gate rank3, tau rank2')
    b, h, t, m = key.shape
    d = value.shape[-1]
    if query.shape != key.shape or value.shape[:3] != (b, h, t) or gate.shape != (b, h, t) or tau.shape != (h, m - 1):
        raise ValueError('inconsistent field input shapes')
    if b < 1 or h < 1 or t < 1 or not 2 <= m <= 64 or not 1 <= d <= 128:
        raise ValueError('admitted shape requires B,H,T>=1,2<=M<=64,1<=D<=128')
    if any(x.dtype != torch.float32 or x.device != key.device or x.device.type != 'cuda' for x in inputs):
        raise ValueError('all inputs must be FP32 on the same CUDA device')
    return _ChunkedDelta.apply(*(x.contiguous() for x in inputs), chunk_size, block_d)
