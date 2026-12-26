"""Private saved-prewrite FP32 delta field with optimized int64+prefetch policy.

Supports the original baseline profiles ('index64', 'prefetch') alongside the
default 'optimized' profile (hoisted scalar alpha=g/norm, 3-op bit-exact
SHRINK=2, adjoint/read reuse, runtime T/B/N, FMA enabled, adaptive warps,
multi-GPU device guard, and dy dtype/device validation).
Imports do not initialize accelerators. All paths are first-order only.
"""
from types import MappingProxyType

import torch
import triton
import triton.language as tl

VERSION = 'arithmetic_saved_prewrite_v2'

# Exact flags: no profile silently enables another named optimization. Division
# remains division: hoisting computes alpha=gate/norm, then alpha_k=alpha*k.
# SHRINK: 0=baseline signed magnitude, 1=dual ReLU, 2=subtract clamp.
_FLAGS = dict(ADJOINT_REUSE=False, HOIST=False, SHRINK=0, SHARED_READ=False,
              PREFETCH=False, RUNTIME_T=False, ENABLE_FP_FUSION=False)
PROFILES = MappingProxyType({
    'index64': MappingProxyType(dict(_FLAGS)),
    'prefetch': MappingProxyType(dict(_FLAGS, PREFETCH=True)),
    'optimized': MappingProxyType(dict(
        ADJOINT_REUSE=True, HOIST=True, SHRINK=2, SHARED_READ=True,
        PREFETCH=True, RUNTIME_T=True, ENABLE_FP_FUSION=True)),
})
PROFILE_NAMES = tuple(PROFILES)


@triton.jit
def _visible(state, threshold, mi, SHRINK: tl.constexpr):
    if SHRINK == 1:
        detail = tl.maximum(state - threshold[:, None], 0.) - tl.maximum(-state - threshold[:, None], 0.)
    elif SHRINK == 2:
        detail = state - tl.minimum(tl.maximum(state, -threshold[:, None]), threshold[:, None])
    else:
        sign = tl.where(state > 0, 1., tl.where(state < 0, -1., 0.))
        detail = sign * tl.maximum(tl.abs(state) - threshold[:, None], 0.)
    return tl.where(mi[:, None] == 0, state, detail)


@triton.jit
def _forward_body(K, Q, V, G, Tau, Y, States, T,
                  M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                  BM: tl.constexpr, BD: tl.constexpr, TILED: tl.constexpr,
                  HOIST: tl.constexpr, SHRINK: tl.constexpr,
                  PREFETCH: tl.constexpr):
    # Widen before every shape product, including tile and partial addresses.
    bh = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64) if TILED else tl.cast(0, tl.int64)
    T64 = tl.cast(T, tl.int64)
    head = bh % H
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    threshold = tl.load(Tau + head * (M - 1) + mi - 1,
                        mask=(mi > 0) & (mi < M), other=0)
    state = tl.full((BM, BD), 0, tl.float32)
    if PREFETCH:
        next_k = tl.load(K + bh * T64 * M + mi, mi < M, other=0)
        next_q = tl.load(Q + bh * T64 * M + mi, mi < M, other=0)
        next_v = tl.load(V + bh * T64 * D + di, di < D, other=0)
        next_gate = tl.load(G + bh * T64)
    for tick in range(T):
        tick64 = tl.cast(tick, tl.int64)
        if PREFETCH:
            k, q, v, gate = next_k, next_q, next_v, next_gate
            ahead = tick64 + 1
            # True ahead loads: the following token is fetched before current
            # read/write arithmetic and retained across the loop iteration.
            next_k = tl.load(K + (bh * T64 + ahead) * M + mi,
                             (ahead < T64) & (mi < M), other=0)
            next_q = tl.load(Q + (bh * T64 + ahead) * M + mi,
                             (ahead < T64) & (mi < M), other=0)
            next_v = tl.load(V + (bh * T64 + ahead) * D + di,
                             (ahead < T64) & (di < D), other=0)
            next_gate = tl.load(G + bh * T64 + ahead, ahead < T64, other=0)
        tl.store(States + ((bh * T64 + tick64) * M + mi[:, None]) * D + di[None, :], state, mask=mask)
        if not PREFETCH:
            q = tl.load(Q + (bh * T64 + tick64) * M + mi, mi < M, other=0)
        visible = _visible(state, threshold, mi, SHRINK)
        y = tl.sum(q[:, None] * visible, 0)
        tl.store(Y + (bh * T64 + tick64) * D + di, y, di < D)
        if not PREFETCH:
            k = tl.load(K + (bh * T64 + tick64) * M + mi, mi < M, other=0)
            v = tl.load(V + (bh * T64 + tick64) * D + di, di < D, other=0)
            gate = tl.load(G + bh * T64 + tick64)
        norm = tl.maximum(tl.sum(k * k, 0), 1.1754943508222875e-38)
        error = v - tl.sum(k[:, None] * state, 0)
        if HOIST:
            alpha = gate / norm
            alpha_k = alpha * k
            state = state + alpha_k[:, None] * error[None, :]
        else:
            state = state + ((gate * k[:, None]) * error[None, :]) / norm


@triton.jit
def _forward(K, Q, V, G, Tau, Y, States, T: tl.constexpr,
             M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
             BM: tl.constexpr, BD: tl.constexpr, TILED: tl.constexpr,
             HOIST: tl.constexpr, SHRINK: tl.constexpr, PREFETCH: tl.constexpr):
    _forward_body(K, Q, V, G, Tau, Y, States, T, M, D, H, BM, BD,
                  TILED, HOIST, SHRINK, PREFETCH)


@triton.jit(do_not_specialize=['T'])
def _forward_runtime(K, Q, V, G, Tau, Y, States, T,
                     M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                     BM: tl.constexpr, BD: tl.constexpr, TILED: tl.constexpr,
                     HOIST: tl.constexpr, SHRINK: tl.constexpr, PREFETCH: tl.constexpr):
    _forward_body(K, Q, V, G, Tau, Y, States, T, M, D, H, BM, BD,
                  TILED, HOIST, SHRINK, PREFETCH)


@triton.jit
def _backward_body(K, Q, V, G, Tau, States, DY, DK, DQ, DV, DG, DTauPartial, T,
                   M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                   NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                   TILED: tl.constexpr, ADJOINT_REUSE: tl.constexpr,
                   SHRINK: tl.constexpr, SHARED_READ: tl.constexpr,
                   PREFETCH: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64) if TILED else tl.cast(0, tl.int64)
    T64 = tl.cast(T, tl.int64)
    head = bh % H
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    threshold = tl.load(Tau + head * (M - 1) + mi - 1,
                        mask=(mi > 0) & (mi < M), other=0)
    adjoint = tl.full((BM, BD), 0, tl.float32)
    dtau = tl.full((BM,), 0, tl.float32)
    if PREFETCH:
        last = bh * T64 + T64 - 1
        next_k = tl.load(K + last * M + mi, mi < M, other=0)
        next_q = tl.load(Q + last * M + mi, mi < M, other=0)
        next_v = tl.load(V + last * D + di, di < D, other=0)
        next_gate = tl.load(G + last)
        next_dy = tl.load(DY + last * D + di, di < D, other=0)
    for reverse in range(T):
        tick = T64 - 1 - tl.cast(reverse, tl.int64)
        state = tl.load(States + ((bh * T64 + tick) * M + mi[:, None]) * D + di[None, :], mask=mask, other=0)
        if PREFETCH:
            k, q, v, gate, dy = next_k, next_q, next_v, next_gate, next_dy
            ahead = tick - 1
            next_k = tl.load(K + (bh * T64 + ahead) * M + mi,
                             (ahead >= 0) & (mi < M), other=0)
            next_q = tl.load(Q + (bh * T64 + ahead) * M + mi,
                             (ahead >= 0) & (mi < M), other=0)
            next_v = tl.load(V + (bh * T64 + ahead) * D + di,
                             (ahead >= 0) & (di < D), other=0)
            next_gate = tl.load(G + bh * T64 + ahead, ahead >= 0, other=0)
            next_dy = tl.load(DY + (bh * T64 + ahead) * D + di,
                              (ahead >= 0) & (di < D), other=0)
        else:
            k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0)
            q = tl.load(Q + (bh * T64 + tick) * M + mi, mi < M, other=0)
            v = tl.load(V + (bh * T64 + tick) * D + di, di < D, other=0)
            gate = tl.load(G + bh * T64 + tick)
            dy = tl.load(DY + (bh * T64 + tick) * D + di, di < D, other=0)
        raw_norm = tl.sum(k * k, 0)
        norm = tl.maximum(raw_norm, 1.1754943508222875e-38)
        alpha = gate / norm
        error = v - tl.sum(k[:, None] * state, 0)
        if ADJOINT_REUSE:
            adj_k = tl.sum(adjoint * k[:, None], 0)
            u = alpha * adj_k
            z = tl.sum(adj_k * error, 0)
        else:
            u = alpha * tl.sum(adjoint * k[:, None], 0)
            z = tl.sum(tl.sum(adjoint * k[:, None] * error[None, :], 1), 0)
        dn = tl.where(raw_norm >= 1.1754943508222875e-38, -alpha * z / norm, 0.)
        dk = alpha * tl.sum(adjoint * error[None, :], 1) - tl.sum(state * u[None, :], 1) + 2 * k * dn
        dg = z / norm
        # Root derivative is one even when state==0; details are STRICT > tau.
        active = (mi[:, None] == 0) | (tl.abs(state) > threshold[:, None])
        sign = tl.where(state > 0, 1., tl.where(state < 0, -1., 0.))
        visible = _visible(state, threshold, mi, SHRINK)
        dq = tl.sum(visible * dy[None, :], 1)
        if SHARED_READ:
            d_state = tl.where(active, q[:, None] * dy[None, :], 0.)
            dtau = dtau + tl.where(mi > 0, tl.sum(-sign * d_state, 1), 0.)
        else:
            dtau = dtau + tl.where(mi > 0, tl.sum(-sign * active * q[:, None] * dy[None, :], 1), 0.)
        if TILED:
            partial_row = (bh * NT + tile) * T64 + tick
        else:
            partial_row = bh * T64 + tick
        tl.store(DK + partial_row * M + mi, dk, mi < M)
        tl.store(DQ + partial_row * M + mi, dq, mi < M)
        tl.store(DV + (bh * T64 + tick) * D + di, u, di < D)
        tl.store(DG + partial_row, dg)
        if SHARED_READ:
            adjoint = adjoint - k[:, None] * u[None, :] + d_state
        else:
            adjoint = adjoint - k[:, None] * u[None, :] + q[:, None] * active * dy[None, :]
    if TILED:
        tau_row = bh * NT + tile
    else:
        tau_row = bh
    tl.store(DTauPartial + tau_row * (M - 1) + mi - 1, dtau, (mi > 0) & (mi < M))


@triton.jit
def _backward(K, Q, V, G, Tau, States, DY, DK, DQ, DV, DG, DTauPartial,
              T: tl.constexpr, M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
              NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
              TILED: tl.constexpr, ADJOINT_REUSE: tl.constexpr,
              SHRINK: tl.constexpr, SHARED_READ: tl.constexpr, PREFETCH: tl.constexpr):
    _backward_body(K, Q, V, G, Tau, States, DY, DK, DQ, DV, DG, DTauPartial,
                   T, M, D, H, NT, BM, BD, TILED, ADJOINT_REUSE, SHRINK,
                   SHARED_READ, PREFETCH)


@triton.jit(do_not_specialize=['T'])
def _backward_runtime(K, Q, V, G, Tau, States, DY, DK, DQ, DV, DG, DTauPartial,
                      T, M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                      NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                      TILED: tl.constexpr, ADJOINT_REUSE: tl.constexpr,
                      SHRINK: tl.constexpr, SHARED_READ: tl.constexpr, PREFETCH: tl.constexpr):
    _backward_body(K, Q, V, G, Tau, States, DY, DK, DQ, DV, DG, DTauPartial,
                   T, M, D, H, NT, BM, BD, TILED, ADJOINT_REUSE, SHRINK,
                   SHARED_READ, PREFETCH)


@triton.jit(do_not_specialize=['N', 'INNER'])
def _reduce_tiles(Partial, Out, N, INNER,
                  NT: tl.constexpr, BLOCK: tl.constexpr):
    """Reduce [BH,NT,INNER] in fixed ascending tile order, no atomics."""
    N64 = tl.cast(N, tl.int64)
    INNER64 = tl.cast(INNER, tl.int64)
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    bh, inner = index // INNER64, index % INNER64
    total = tl.full((BLOCK,), 0, tl.float32)
    for tile in tl.static_range(NT):
        total = total + tl.load(Partial + (bh * NT + tile) * INNER64 + inner,
                                index < N64, other=0)
    tl.store(Out + index, total, index < N64)


@triton.jit(do_not_specialize=['B'])
def _reduce_tau(Partial, Out, B, H: tl.constexpr,
                DETAILS: tl.constexpr, NT: tl.constexpr,
                BD_TAU: tl.constexpr, BLOCK_B: tl.constexpr):
    """Deterministic reduction over batch and tile per head, coalesced over DETAILS."""
    head = tl.program_id(0).to(tl.int64)
    di = tl.arange(0, BD_TAU)
    B64 = tl.cast(B, tl.int64)
    acc = tl.full((BD_TAU,), 0., tl.float32)
    b_blocks = (B + BLOCK_B - 1) // BLOCK_B
    for bb in range(b_blocks):
        bi = tl.cast(bb, tl.int64) * BLOCK_B + tl.arange(0, BLOCK_B)
        b_valid = bi < B64
        for tile in tl.static_range(NT):
            offset = ((bi[:, None] * H + head) * NT + tile) * DETAILS + di[None, :]
            vals = tl.load(Partial + offset, b_valid[:, None] & (di[None, :] < DETAILS), other=0.)
            acc = acc + tl.sum(vals, axis=0)
    tl.store(Out + head * DETAILS + di, acc, di < DETAILS)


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


class _FusedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, query, value, gate, tau, profile, block_d, num_warps):
        b, h, t, m = key.shape
        d = value.shape[-1]
        flags = PROFILES[profile]
        tiled = block_d is not None
        bm = triton.next_power_of_2(m)
        bd = block_d if tiled else triton.next_power_of_2(d)
        nt = triton.cdiv(d, bd) if tiled else 1
        warps = num_warps if num_warps is not None else (8 if bm * bd >= 4096 else 4)
        y = torch.empty((b, h, t, d), device=key.device, dtype=torch.float32)
        states = torch.empty((b, h, t, m, d), device=key.device, dtype=torch.float32)
        kernel = _forward_runtime if flags['RUNTIME_T'] else _forward
        with torch.cuda.device(key.device):
            kernel[(b * h, nt)](
                key, query, value, gate, tau, y, states,
                T=t, M=m, D=d, H=h, BM=bm, BD=bd,
                TILED=tiled, HOIST=flags['HOIST'], SHRINK=flags['SHRINK'],
                PREFETCH=flags['PREFETCH'], num_warps=warps,
                enable_fp_fusion=flags['ENABLE_FP_FUSION'])
        ctx.save_for_backward(key, query, value, gate, tau, states)
        ctx.profile, ctx.block_d, ctx.num_warps = profile, block_d, warps
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        key, query, value, gate, tau, states = ctx.saved_tensors
        dy = _prepare_dy(dy, value)
        b, h, t, m = key.shape
        d = value.shape[-1]
        flags = PROFILES[ctx.profile]
        tiled = ctx.block_d is not None
        bm = triton.next_power_of_2(m)
        bd = ctx.block_d if tiled else triton.next_power_of_2(d)
        nt = triton.cdiv(d, bd) if tiled else 1
        dk, dq, dv, dg = [torch.empty_like(x) for x in (key, query, value, gate)]
        options = dict(device=key.device, dtype=torch.float32)
        use_partials = tiled and nt > 1
        if use_partials:
            dkp = torch.empty((b * h, nt, t, m), **options)
            dqp = torch.empty_like(dkp)
            dgp = torch.empty((b * h, nt, t), **options)
            dtp = torch.empty((b * h, nt, m - 1), **options)
        else:
            dkp, dqp, dgp = dk, dq, dg
            dtp = torch.empty((b, h, m - 1), **options)
        kernel = _backward_runtime if flags['RUNTIME_T'] else _backward
        with torch.cuda.device(key.device):
            kernel[(b * h, nt)](
                key, query, value, gate, tau, states, dy,
                dkp, dqp, dv, dgp, dtp, T=t, M=m, D=d, H=h,
                NT=nt, BM=bm, BD=bd, TILED=use_partials,
                ADJOINT_REUSE=flags['ADJOINT_REUSE'], SHRINK=flags['SHRINK'],
                SHARED_READ=flags['SHARED_READ'], PREFETCH=flags['PREFETCH'],
                num_warps=ctx.num_warps, enable_fp_fusion=flags['ENABLE_FP_FUSION'])
            if use_partials:
                for partial, out, inner in ((dkp, dk, t * m), (dqp, dq, t * m), (dgp, dg, t)):
                    _reduce_tiles[(triton.cdiv(b * h * inner, 128),)](
                        partial, out, N=b * h * inner, INNER=inner, NT=nt, BLOCK=128,
                        num_warps=4, enable_fp_fusion=flags['ENABLE_FP_FUSION'])
                dtau = torch.empty_like(tau)
                bd_tau = max(16, triton.next_power_of_2(m - 1))
                _reduce_tau[(h,)](
                    dtp, dtau, B=b, H=h, DETAILS=m - 1, NT=nt,
                    BD_TAU=bd_tau, BLOCK_B=16,
                    num_warps=4, enable_fp_fusion=flags['ENABLE_FP_FUSION'])
            else:
                dtau = dtp.sum(0)
        return dk, dq, dv, dg, dtau, None, None, None


def fused_delta_read(key, query, value, gate, tau, *, profile='optimized', block_d=None, num_warps=None):
    """Saved-prewrite FP32 delta field operator with first-order gradients.

    Defaults to the 'optimized' profile (hoisted scalar alpha, 3-op SHRINK=2,
    adjoint/read reuse, prefetch, runtime T, FMA enabled, adaptive warps to
    prevent register spilling on large M*D shapes).
    """
    if profile not in PROFILES:
        raise ValueError(f'profile must be one of {PROFILE_NAMES}')
    if block_d is not None and (type(block_d) is not int or block_d not in (16, 32, 64, 128)):
        raise ValueError('block_d must be None or one of 16, 32, 64, 128')
    if num_warps is not None and (type(num_warps) is not int or num_warps not in (1, 2, 4, 8)):
        raise ValueError('num_warps must be None or one of 1, 2, 4, 8')
    inputs = key, query, value, gate, tau
    if any(not isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError('all field inputs must be tensors')
    if (key.ndim != 4 or query.ndim != 4 or value.ndim != 4
            or gate.ndim != 3 or tau.ndim != 2):
        raise ValueError('K/Q/V must have rank4, G rank3, tau rank2')
    b, h, t, m = key.shape
    d = value.shape[-1]
    if (query.shape != key.shape or value.shape[:3] != (b, h, t)
            or gate.shape != (b, h, t) or tau.shape != (h, m - 1)):
        raise ValueError('inconsistent field input shapes')
    if b < 1 or h < 1 or t < 1 or not 2 <= m <= 64 or not 1 <= d <= 128:
        raise ValueError('admitted shape requires B,H,T>=1,2<=M<=64,1<=D<=128')
    if any(x.dtype != torch.float32 or x.device != key.device
           or x.device.type != 'cuda' for x in inputs):
        raise ValueError('all inputs must be FP32 on the same CUDA device')
    return _FusedDelta.apply(*(x.contiguous() for x in inputs), profile, block_d, num_warps)
