"""Exact UT/WY chunked gated delta-field Triton kernels.

Forward recurrence (read-before-write with soft detail shrinkage):
  y_t     = q_t^T vis(S_t, tau)
  r_t     = ||k_t||_2^2, n_t = max(r_t, 2^-126), alpha_t = g_t / n_t
  e_t     = v_t - gamma_t * (S_t^T k_t)
  S_{t+1} = gamma_t * (I - alpha_t k_t k_t^T) S_t + alpha_t k_t v_t^T

Tensor shapes per tick t:
  S_t, Lambda: (M, D)    k_t, q_t: (M,)    v_t, y_t, e_t, a, u, dy_t: (D,)
  g_t, gamma_t, r_t, n_t, alpha_t, z: scalar    tau: (H, M - 1)

Adjoint / VJP:
  With Lambda = dL/dS_{t+1} in R^{M x D}, a = Lambda^T k_t in R^D,
  u = alpha_t * a in R^D, z = a^T e_t in R:
    dv_t     = u
    dg_t     = z / n_t
    dn_t     = -alpha_t * z / n_t * 1[r_t >= 2^-126]
    dgamma_t = <Lambda - k_t u^T, S_t>
    dk_t     = alpha_t * Lambda e_t - gamma_t * (S_t @ u) + 2 * k_t * dn_t
               (note: S_t @ u is the (M, D) @ (D,) -> R^M contraction, NOT S_t^T u)
    dq_t     = vis(S_t, tau) dy_t
    dtau     = -sum_d sign(S_t) * active * q_t * dy_t
    lambda_t = gamma_t * (Lambda - k_t u^T) + active * (q_t dy_t^T)
"""
from functools import lru_cache

import torch
import triton
import triton.language as tl

from . import chunked as _chunked_mod


@lru_cache(maxsize=1)
def _shared():
    return _chunked_mod


@lru_cache(maxsize=16)
def _device_budget(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    l2_bytes = int(getattr(props, 'L2_cache_size', 0))
    sm_count = int(getattr(props, 'multi_processor_count', 0))
    l2_budget = max(4 * 1024 * 1024, (l2_bytes * 2) // 3) if l2_bytes > 0 else 48 * 1024 * 1024
    target_ctas = max(64, (sm_count * 3) // 2) if sm_count > 0 else 192
    return l2_budget, target_ctas


def _resolve_block_d(d, block_d):
    if block_d is None:
        return min(64, max(16, triton.next_power_of_2(d)))
    if type(block_d) is not int or block_d not in (16, 32, 64):
        raise ValueError('block_d must be None or one of 16, 32, 64')
    return block_d


def _allocation_plan(b, h, t, m, d, *, chunk_size=32, block_d=None, device=None):
    if any(type(x) is not int for x in (b, h, t, m, d)) or min(b, h, t) < 1 or not 2 <= m <= 64 or not 1 <= d <= 128:
        raise ValueError('admitted shape requires integer B,H,T>=1,2<=M<=64,1<=D<=128')
    if type(chunk_size) is not int or not 1 <= chunk_size <= 64:
        raise ValueError('chunk_size must be an integer in [1,64]')
    bd = _resolve_block_d(d, block_d)
    nc = (t + chunk_size - 1) // chunk_size
    nt = (d + bd - 1) // bd
    bytes_per_lane = b * h * chunk_size * m * d * 4
    l2_budget, target_ctas = 48 * 1024 * 1024, 192
    if device is not None:
        dev = torch.device(device)
        if dev.type == 'cuda':
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            l2_budget, target_ctas = _device_budget(idx)
    lanes_by_ctas = max(1, (target_ctas + b * h - 1) // (b * h))
    lanes_by_l2 = max(1, l2_budget // max(bytes_per_lane, 1))
    lanes = min(nc, 16, max(2, min(lanes_by_ctas, lanes_by_l2))) if nc >= 2 else 1
    return dict(chunk_size=chunk_size, block_d=bd, chunks=nc, tiles=nt, lanes=lanes)


@triton.jit
def _chunk_decay_scan(gam, ci, C: tl.constexpr):
    """O(log C) zero-safe log-prefix decay scan over a chunk.

    Load-bearing invariant: padded tail entries (ci >= C or tick >= T) MUST
    have gam == 1.0 (is_zero == 0, log_g == 0.0) so z_inc[C-1] and cs_inc[C-1]
    equal the product over valid ticks in the chunk.
    """
    is_zero = (gam <= 0.0).to(tl.int32)
    z_inc = tl.cumsum(is_zero, axis=0)
    z_before = z_inc - is_zero
    gam_nz = tl.where(gam > 0.0, gam, 1.0)
    log_g = tl.log(gam_nz)
    cs_inc = tl.cumsum(log_g, axis=0)
    cs_before = cs_inc - log_g
    z_last = tl.sum(tl.where(ci == (C - 1), z_inc, 0), axis=0)
    cs_last = tl.sum(tl.where(ci == (C - 1), cs_inc, 0.0), axis=0)
    return z_inc, z_before, cs_inc, cs_before, z_last, cs_last


@triton.jit
def _block_doubling_inv(A, ci, C: tl.constexpr):
    """Exact block-doubling inverse of unit-lower-triangular (I + A) for C in [2, 64]."""
    eye = tl.where(ci[:, None] == ci[None, :], 1., 0.)
    mask1 = (ci[:, None] == ci[None, :] + 1) & ((ci[:, None] & 1) == 1)
    tinv = eye - tl.where(mask1, A, 0.)
    if C > 2:
        mask2 = ((ci[:, None] // 2) == (ci[None, :] // 2) + 1) & (((ci[:, None] // 2) & 1) == 1)
        tinv = tinv - tl.dot(tinv, tl.dot(tl.where(mask2, A, 0.), tinv, input_precision='ieee'), input_precision='ieee')
    if C > 4:
        mask4 = ((ci[:, None] // 4) == (ci[None, :] // 4) + 1) & (((ci[:, None] // 4) & 1) == 1)
        tinv = tinv - tl.dot(tinv, tl.dot(tl.where(mask4, A, 0.), tinv, input_precision='ieee'), input_precision='ieee')
    if C > 8:
        mask8 = ((ci[:, None] // 8) == (ci[None, :] // 8) + 1) & (((ci[:, None] // 8) & 1) == 1)
        tinv = tinv - tl.dot(tinv, tl.dot(tl.where(mask8, A, 0.), tinv, input_precision='ieee'), input_precision='ieee')
    if C > 16:
        mask16 = ((ci[:, None] // 16) == (ci[None, :] // 16) + 1) & (((ci[:, None] // 16) & 1) == 1)
        tinv = tinv - tl.dot(tinv, tl.dot(tl.where(mask16, A, 0.), tinv, input_precision='ieee'), input_precision='ieee')
    if C > 32:
        mask32 = ((ci[:, None] // 32) == (ci[None, :] // 32) + 1) & (((ci[:, None] // 32) & 1) == 1)
        tinv = tinv - tl.dot(tinv, tl.dot(tl.where(mask32, A, 0.), tinv, input_precision='ieee'), input_precision='ieee')
    return tinv


@triton.jit(do_not_specialize=['T', 'NC'])
def _prepare_wu_gated(K, V, G, Gamma, W, K_tilde, P_inc, Writes, Tinv, T, NC,
                      M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                      NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                      BC: tl.constexpr, SAVE_TINV: tl.constexpr = False):
    """Exact gated UT/WY preparation via block-doubling inverse of (I + tril(A_gated, -1))."""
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
    # Tail-padding MUST use other=1.0 so padded slots carry identity decay into P_inc[..., C-1] and k_tilde_scale.
    gam = tl.load(Gamma + bh * T64 + tick, valid, other=1.)
    raw_norm = tl.sum(k * k, axis=1)
    norm = tl.maximum(raw_norm, 1.1754943508222875e-38)
    alpha = tl.where(valid & (raw_norm >= 1.1754943508222875e-38), g / norm, 0.)

    # O(log C) zero-safe log-prefix decay scan:
    # p_inc[i] = prod_{l=0}^i gam[l], G_sa[i, j] = prod_{l=j+1}^i gam[l] for i > j,
    # k_tilde_scale[j] = prod_{l=j+1}^{C-1} gam[l].
    z_inc, _, cs_inc, _, z_last, cs_last = _chunk_decay_scan(gam, ci, C)
    p_inc = tl.where(z_inc == 0, tl.exp(tl.where(z_inc == 0, cs_inc, 0.0)), 0.0)
    in_kt = z_last == z_inc
    k_tilde_scale = tl.where(in_kt, tl.exp(tl.where(in_kt, cs_last - cs_inc, 0.0)), 0.0)

    k_tilde = k * tl.where(valid, k_tilde_scale, 0.)[:, None]
    tl.store(K_tilde + ((bh * NC64 + chunk) * C + ci[:, None]) * M + mi[None, :],
             k_tilde, valid[:, None] & (mi[None, :] < M))
    tl.store(P_inc + (bh * NC64 + chunk) * C + ci, p_inc, ci < C)

    ak_s0 = (alpha * p_inc)[:, None] * k
    if C > 1:
        gram = tl.dot(k, tl.trans(k), input_precision='ieee')
        in_sa = (ci[:, None] > ci[None, :]) & (z_inc[:, None] == z_inc[None, :])
        G_sa = tl.where(in_sa, tl.exp(tl.where(in_sa, cs_inc[:, None] - cs_inc[None, :], 0.0)), 0.0)
        A = (alpha[:, None] * G_sa) * gram
        tinv = _block_doubling_inv(A, ci, C)
        if SAVE_TINV:
            tinv_mask = (ci[:, None] < C) & (ci[None, :] < C)
            tl.store(
                Tinv + ((bh * NC64 + chunk) * C + ci[:, None]) * C + ci[None, :],
                tinv,
                tinv_mask,
            )
        w = tl.dot(tinv, ak_s0, input_precision='ieee')
    else:
        w = ak_s0

    tl.store(W + ((bh * NC64 + chunk) * C + ci[:, None]) * M + mi[None, :],
             w, valid[:, None] & (mi[None, :] < M))

    for tile in tl.static_range(NT):
        di = tile * BD + tl.arange(0, BD)
        dmask = di[None, :] < D
        v = tl.load(V + (bh * T64 + tick[:, None]) * D + di[None, :],
                    valid[:, None] & dmask, other=0.)
        av = alpha[:, None] * v
        u = tl.dot(tinv, av, input_precision='ieee') if C > 1 else av
        tl.store(Writes + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :],
                 u, valid[:, None] & dmask)


@triton.jit(do_not_specialize=['T', 'NC'])
def _boundary_forward_gated(K_tilde, W, Writes, P_inc, Starts, Initial, Final, T, NC,
                            M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                            BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
                            HAS_INITIAL: tl.constexpr, WRITE_FINAL: tl.constexpr):
    """Serial gated chunk-boundary scan; overwrites Writes = U - W @ S_0."""
    bh = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    ci = tl.arange(0, BC)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    state_offset = (bh * M + mi[:, None]) * D + di[None, :]
    state = tl.load(Initial + state_offset, mask, other=0.) if HAS_INITIAL else tl.full((BM, BD), 0., tl.float32)

    for chunk in range(NC):
        chunk64 = tl.cast(chunk, tl.int64)
        tl.store(Starts + ((bh * NC64 + chunk64) * M + mi[:, None]) * D + di[None, :], state, mask)
        tick = chunk64 * C + ci
        valid = (ci < C) & (tick < T64)
        k_t = tl.load(K_tilde + ((bh * NC64 + chunk64) * C + ci[:, None]) * M + mi[None, :],
                      valid[:, None] & (mi[None, :] < M), other=0.)
        w = tl.load(W + ((bh * NC64 + chunk64) * C + ci[:, None]) * M + mi[None, :],
                    valid[:, None] & (mi[None, :] < M), other=0.)
        u_ptr = Writes + ((bh * NC64 + chunk64) * C + ci[:, None]) * D + di[None, :]
        u_mask = valid[:, None] & (di[None, :] < D)
        u = tl.load(u_ptr, u_mask, other=0.)
        writes = u - tl.dot(w, state, input_precision='ieee')
        tl.store(u_ptr, writes, u_mask)
        # Relies on tail-padding gam=1.0 in _prepare_wu_gated so P_inc[..., C-1] holds total chunk decay.
        chunk_decay = tl.load(P_inc + (bh * NC64 + chunk64) * C + (C - 1))
        state = chunk_decay * state + tl.dot(tl.trans(k_t), writes, input_precision='ieee')
    if WRITE_FINAL:
        tl.store(Final + state_offset, state, mask)


@triton.jit(do_not_specialize=['T', 'NC'])
def _local_forward_gated(K, Q, Gamma, Writes, Tau, Starts, Y, T, NC,
                         M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                         C: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    """Chunk-local gated forward read pass from precomputed Starts and Writes."""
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
            q = tl.load(Q + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            gam = tl.load(Gamma + bh * T64 + tick)
            write = tl.load(Writes + ((bh * NC64 + chunk) * C + local) * D + di, di < D, other=0.)

            detail = state - tl.minimum(tl.maximum(state, -threshold[:, None]), threshold[:, None])
            visible = tl.where(mi[:, None] == 0, state, detail)
            y = tl.sum(q[:, None] * visible, 0)
            tl.store(Y + (bh * T64 + tick) * D + di, y, di < D)
            state = gam * state + k[:, None] * write[None, :]


@triton.jit(do_not_specialize=['T', 'NC'])
def _local_summary_gated(K, Q, G, Gamma, Writes, Tau, Starts, DY,
                         Residual, DQPartial, DTauPartial, ActiveBits,
                         T, NC,
                         M: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                         C: tl.constexpr, NT: tl.constexpr,
                         BM: tl.constexpr, BD: tl.constexpr, WIDE_MASK: tl.constexpr):
    """Per-chunk forward mask/dq/dtau pass + immediate register reverse summary Residual."""
    tl.static_assert(C <= 32 or WIDE_MASK, 'C > 32 requires WIDE_MASK=True')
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
    dtau = tl.full((BM,), 0., tl.float32)
    mask_ty = tl.uint64 if WIDE_MASK else tl.uint32
    out_ty = tl.int64 if WIDE_MASK else tl.int32
    active_bits = tl.full((BM, BD), 0, mask_ty)
    one_bit = tl.cast(1, mask_ty)
    zero_bit = tl.cast(0, mask_ty)

    for local in range(C):
        tick = chunk * C + local
        if tick < T64:
            q = tl.load(Q + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            gam = tl.load(Gamma + bh * T64 + tick)
            dy = tl.load(DY + (bh * T64 + tick) * D + di, di < D, other=0.)
            write = tl.load(Writes + ((bh * NC64 + chunk) * C + local) * D + di, di < D, other=0.)

            active = (mi[:, None] == 0) | (tl.abs(state) > threshold[:, None])
            # Bit position = local tick index; paired with unpack in reverse loop below and _replay_backward_gated.
            bit = one_bit << tl.cast(local, mask_ty)
            active_bits = active_bits | tl.where(active, bit, zero_bit)

            sign = tl.where(state > 0, 1., tl.where(state < 0, -1., 0.))
            detail = state - tl.minimum(tl.maximum(state, -threshold[:, None]), threshold[:, None])
            visible = tl.where(mi[:, None] == 0, state, detail)
            dq = tl.sum(visible * dy[None, :], 1)
            tl.store(DQPartial + ((bh * NT + tile) * T64 + tick) * M + mi, dq, mi < M)

            active_dy = tl.where(active, dy[None, :], 0.)
            dtau = dtau - q * tl.sum(sign * active_dy, 1)
            state = gam * state + k[:, None] * write[None, :]

    tl.store(DTauPartial + ((bh * NT + tile) * NC64 + chunk) * (M - 1) + mi - 1,
             dtau, (mi > 0) & (mi < M))
    tl.store(ActiveBits + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :],
             tl.cast(active_bits, out_ty, bitcast=True), mask)

    # Reverse pass from zero terminal adjoint using in-register active_bits -> exact Residual
    adjoint = tl.full((BM, BD), 0., tl.float32)
    for reverse in range(C):
        local = C - 1 - reverse
        tick = chunk * C + local
        if tick < T64:
            k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            q = tl.load(Q + (bh * T64 + tick) * M + mi, mi < M, other=0.)
            g = tl.load(G + bh * T64 + tick)
            gam = tl.load(Gamma + bh * T64 + tick)
            dy = tl.load(DY + (bh * T64 + tick) * D + di, di < D, other=0.)
            norm = tl.maximum(tl.sum(k * k, 0), 1.1754943508222875e-38)
            u = (g / norm) * tl.sum(adjoint * k[:, None], 0)
            active = ((active_bits >> tl.cast(local, mask_ty)) & one_bit) != zero_bit
            adjoint = gam * (adjoint - k[:, None] * u[None, :]) + tl.where(active, q[:, None] * dy[None, :], 0.)

    tl.store(Residual + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], adjoint, mask)


@triton.jit(do_not_specialize=['T', 'NC'])
def _boundary_backward_gated(K_tilde, W, P_inc, Residual, Terminals, T, NC,
                             M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                             BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr):
    """Reverse chunk-boundary adjoint propagation: P_c^T adj = ChunkDecay * adj - W^T (K_tilde adj) + Residual."""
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
        chunk = tl.cast(NC - 1 - reverse, tl.int64)
        tl.store(Terminals + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], adjoint, mask)
        tick = chunk * C + ci
        valid = (ci < C) & (tick < T64)
        k_t = tl.load(K_tilde + ((bh * NC64 + chunk) * C + ci[:, None]) * M + mi[None, :],
                      valid[:, None] & (mi[None, :] < M), other=0.)
        w = tl.load(W + ((bh * NC64 + chunk) * C + ci[:, None]) * M + mi[None, :],
                    valid[:, None] & (mi[None, :] < M), other=0.)
        projected = tl.dot(k_t, adjoint, input_precision='ieee')
        # Relies on tail-padding gam=1.0 in _prepare_wu_gated so P_inc[..., C-1] holds total chunk decay.
        chunk_decay = tl.load(P_inc + (bh * NC64 + chunk) * C + (C - 1))
        residual = tl.load(Residual + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
        adjoint = chunk_decay * adjoint - tl.dot(tl.trans(w), projected, input_precision='ieee') + residual


@triton.jit(do_not_specialize=['T', 'NC', 'LANES'])
def _replay_backward_gated(K, Q, V, G, Gamma, Writes, Starts, DY, Terminals, ActiveBits,
                           Scratch, DKPartial, DV, DGPartial, DGammaPartial,
                           T, NC, LANES,
                           M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                           NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                           WIDE_MASK: tl.constexpr):
    """Multi-lane chunk-parallel forward state scratch + reverse full adjoint computation."""
    tl.static_assert(C <= 32 or WIDE_MASK, 'C > 32 requires WIDE_MASK=True')
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    L64 = tl.cast(LANES, tl.int64)
    bh = pid // L64
    lane = pid % L64
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    mask = (mi[:, None] < M) & (di[None, :] < D)
    mask_ty = tl.uint64 if WIDE_MASK else tl.uint32
    one_bit = tl.cast(1, mask_ty)
    zero_bit = tl.cast(0, mask_ty)

    chunk = lane
    while chunk < NC64:
        # 1. Reconstruct chunk prewrite states into Scratch[bh, lane, local, mi, di]
        state = tl.load(Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
        for local in range(C):
            tick = chunk * C + local
            if tick < T64:
                tl.store(Scratch + (((bh * L64 + lane) * C + local) * M + mi[:, None]) * D + di[None, :],
                         state, mask)
                k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0.)
                gam = tl.load(Gamma + bh * T64 + tick)
                write = tl.load(Writes + ((bh * NC64 + chunk) * C + local) * D + di, di < D, other=0.)
                state = gam * state + k[:, None] * write[None, :]

        # 2. Reverse chunk backward pass using same-thread Scratch and prepacked ActiveBits
        adjoint = tl.load(Terminals + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
        raw_bits = tl.load(ActiveBits + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0)
        active_bits = tl.cast(raw_bits, mask_ty, bitcast=True)
        for reverse in range(C):
            local = C - 1 - reverse
            tick = chunk * C + local
            if tick < T64:
                state_i = tl.load(Scratch + (((bh * L64 + lane) * C + local) * M + mi[:, None]) * D + di[None, :],
                                  mask, other=0.)
                k = tl.load(K + (bh * T64 + tick) * M + mi, mi < M, other=0.)
                q = tl.load(Q + (bh * T64 + tick) * M + mi, mi < M, other=0.)
                v = tl.load(V + (bh * T64 + tick) * D + di, di < D, other=0.)
                g = tl.load(G + bh * T64 + tick)
                gam = tl.load(Gamma + bh * T64 + tick)
                dy = tl.load(DY + (bh * T64 + tick) * D + di, di < D, other=0.)

                raw_norm = tl.sum(k * k, 0)
                norm = tl.maximum(raw_norm, 1.1754943508222875e-38)
                inv_norm = 1.0 / norm
                alpha = g * inv_norm

                # err = v - gamma * (state_i^T k)
                s_k = tl.sum(state_i * k[:, None], 0)
                error = v - gam * s_k
                adj_k = tl.sum(adjoint * k[:, None], 0)
                u = alpha * adj_k
                z = tl.sum(adj_k * error, 0)
                dn = tl.where(raw_norm >= 1.1754943508222875e-38, -alpha * z * inv_norm, 0.)

                dk = alpha * tl.sum(adjoint * error[None, :], 1) - gam * tl.sum(state_i * u[None, :], 1) + 2.0 * k * dn
                dg = z * inv_norm
                b_adj = adjoint - k[:, None] * u[None, :]
                dgam = tl.sum(b_adj * state_i)

                row = (bh * NT + tile) * T64 + tick
                tl.store(DKPartial + row * M + mi, dk, mi < M)
                tl.store(DV + (bh * T64 + tick) * D + di, u, di < D)
                tl.store(DGPartial + row, dg)
                tl.store(DGammaPartial + row, dgam)

                # Paired with (one_bit << local) packing in _local_summary_gated.
                active = ((active_bits >> tl.cast(local, mask_ty)) & one_bit) != zero_bit
                adjoint = gam * b_adj + tl.where(active, q[:, None] * dy[None, :], 0.)

        chunk += L64


class _GatedRecomputeChunked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, query, value, gate, decay, tau, chunk_size, block_d):
        b, h, t, m = key.shape
        d = value.shape[-1]
        plan = _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
        c, bd, nc, nt = plan['chunk_size'], plan['block_d'], plan['chunks'], plan['tiles']
        bm = max(16, triton.next_power_of_2(m))
        bc = max(16, triton.next_power_of_2(c))
        shared = _shared()
        shared._check_grid_x(b * h, 'boundary grid.x')
        wu_grid = shared._chunk_grid(b * h, nc)
        local_grid = shared._chunk_grid(b * h, nc, nt)
        options = dict(device=key.device, dtype=torch.float32)

        y = torch.empty((b, h, t, d), **options)
        starts = torch.empty((b * h, nc, m, d), **options)
        w = torch.empty((b * h, nc, c, m), **options)
        k_tilde = torch.empty((b * h, nc, c, m), **options)
        p_inc = torch.empty((b * h, nc, c), **options)
        writes = torch.empty((b * h, nc, c, d), **options)
        warps = shared._warps(bm, bd)
        launch = dict(num_warps=warps, enable_fp_fusion=True)

        with torch.cuda.device(key.device):
            _prepare_wu_gated[wu_grid](
                key, value, gate, decay, w, k_tilde, p_inc, writes, p_inc, T=t, NC=nc,
                M=m, D=d, C=c, NT=nt, BM=bm, BD=bd, BC=bc, SAVE_TINV=False,
                num_warps=shared._warps(bc, max(bm, bd)), enable_fp_fusion=True)
            _boundary_forward_gated[(b * h, nt)](
                k_tilde, w, writes, p_inc, starts, starts, starts, T=t, NC=nc,
                M=m, D=d, C=c, BM=bm, BD=bd, BC=bc,
                HAS_INITIAL=False, WRITE_FINAL=False, **launch)
            _local_forward_gated[local_grid](
                key, query, decay, writes, tau, starts, y, T=t, NC=nc,
                M=m, D=d, H=h, C=c, BM=bm, BD=bd, **launch)

        ctx.save_for_backward(key, query, value, gate, decay, tau, starts, w, k_tilde, p_inc, writes)
        ctx.chunk_size = c
        ctx.block_d = bd
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        key, query, value, gate, decay, tau, starts, w, k_tilde, p_inc, writes = ctx.saved_tensors
        shared = _shared()
        dy = shared._prepare_dy(dy, value)
        b, h, t, m = key.shape
        d = value.shape[-1]
        plan = _allocation_plan(b, h, t, m, d, chunk_size=ctx.chunk_size, block_d=ctx.block_d, device=key.device)
        c, bd, nc, nt, lanes = plan['chunk_size'], plan['block_d'], plan['chunks'], plan['tiles'], plan['lanes']
        bm = max(16, triton.next_power_of_2(m))
        bc = max(16, triton.next_power_of_2(c))
        wide_mask = c > 32
        shared._check_grid_x(b * h, 'boundary grid.x')
        chunk_grid = shared._chunk_grid(b * h, nc, nt)
        lane_grid = shared._chunk_grid(b * h, lanes, nt)
        options = dict(device=key.device, dtype=torch.float32)

        mask_dtype = torch.int64 if wide_mask else torch.int32
        active_bits = torch.empty((b * h, nc, m, d), device=key.device, dtype=mask_dtype)
        residual = torch.empty((b * h, nc, m, d), **options)
        terminals = torch.empty((b * h, nc, m, d), **options)
        scratch = torch.empty((b * h, lanes, c, m, d), **options)

        dk, dq, dv, dg, dgam, dtau = [torch.empty_like(x) for x in (key, query, value, gate, decay, tau)]
        if nt == 1:
            dkp, dqp, dgp, dgamp = dk, dq, dg, dgam
        else:
            dkp = torch.empty((b * h, nt, t, m), **options)
            dqp = torch.empty_like(dkp)
            dgp = torch.empty((b * h, nt, t), **options)
            dgamp = torch.empty_like(dgp)
        dtp = torch.empty((b * h, nt, nc, m - 1), **options)

        warps = shared._warps(bm, bd)
        bwd_warps = 2 if bm * bd <= 2048 else 4
        launch = dict(num_warps=warps, enable_fp_fusion=True)

        with torch.cuda.device(key.device):
            _local_summary_gated[chunk_grid](
                key, query, gate, decay, writes, tau, starts, dy,
                residual, dqp, dtp, active_bits,
                T=t, NC=nc, M=m, D=d, H=h, C=c, NT=nt,
                BM=bm, BD=bd, WIDE_MASK=wide_mask, **launch)
            _boundary_backward_gated[(b * h, nt)](
                k_tilde, w, p_inc, residual, terminals, T=t, NC=nc,
                M=m, D=d, C=c, BM=bm, BD=bd, BC=bc, **launch)
            del residual
            _replay_backward_gated[lane_grid](
                key, query, value, gate, decay, writes, starts, dy, terminals, active_bits,
                scratch, dkp, dv, dgp, dgamp,
                T=t, NC=nc, LANES=lanes, M=m, D=d, C=c, NT=nt,
                BM=bm, BD=bd, WIDE_MASK=wide_mask,
                num_warps=bwd_warps, enable_fp_fusion=True)
            del terminals, active_bits, scratch
            if nt > 1:
                for partial, out, inner in ((dkp, dk, t * m), (dqp, dq, t * m), (dgp, dg, t), (dgamp, dgam, t)):
                    grid_n = triton.cdiv(b * h * inner, 128)
                    shared._check_grid_x(grid_n, 'reduce_tiles grid.x')
                    shared._reduce_tiles[(grid_n,)](
                        partial, out, N=b * h * inner, INNER=inner, NT=nt, BLOCK=128,
                        num_warps=4, enable_fp_fusion=True)
            shared._reduce_tau_deterministic(dtp, dtau, b, h, nt, nc, m - 1, enable_fp_fusion=True)
        return dk, dq, dv, dg, dgam, dtau, None, None


def _validate_inputs(key, query, value, gate, decay, tau):
    inputs = key, query, value, gate, decay, tau
    if any(not isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError('all field inputs must be tensors')
    if tuple(x.ndim for x in inputs) != (4, 4, 4, 3, 3, 2):
        raise ValueError('K/Q/V rank4, gate/decay rank3, tau rank2 required')
    b, h, t, m = key.shape
    d = value.shape[-1]
    if query.shape != key.shape or value.shape[:3] != (b, h, t) or gate.shape != (b, h, t) or decay.shape != (b, h, t) or tau.shape != (h, m - 1):
        raise ValueError('inconsistent gated field input shapes')
    if any(x.dtype != torch.float32 or x.device != key.device or x.device.type != 'cuda' for x in inputs):
        raise ValueError('all gated field inputs must be FP32 on the same CUDA device')
    return b, h, t, m, d


def fused_gated_delta_read(key, query, value, gate, decay, tau, *, chunk_size=32, block_d=None):
    """Exact gated delta forward/backward kernel."""
    b, h, t, m, d = _validate_inputs(key, query, value, gate, decay, tau)
    _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
    return _GatedRecomputeChunked.apply(
        key.contiguous(), query.contiguous(), value.contiguous(),
        gate.contiguous(), decay.contiguous(), tau.contiguous(),
        chunk_size, block_d,
    )


def fused_gated_delta_stateful(key, query, value, gate, decay, tau, *,
                               initial_state=None, chunk_size=32, block_d=None):
    """No-grad gated chunked forward returning (reads, final_state)."""
    b, h, t, m, d = _validate_inputs(key, query, value, gate, decay, tau)
    plan = _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
    c, bd, nc, nt = plan['chunk_size'], plan['block_d'], plan['chunks'], plan['tiles']
    bm = max(16, triton.next_power_of_2(m))
    bc = max(16, triton.next_power_of_2(c))
    shared = _shared()
    options = dict(device=key.device, dtype=torch.float32)

    if initial_state is None:
        init = torch.empty((0,), **options)
        has_initial = False
    else:
        if initial_state.shape != (b, h, m, d) or initial_state.dtype != torch.float32 or initial_state.device != key.device:
            raise ValueError('invalid initial_state')
        init = initial_state.contiguous()
        has_initial = True

    k_c, q_c, v_c, g_c, gam_c, tau_c = [x.contiguous() for x in (key, query, value, gate, decay, tau)]
    y = torch.empty((b, h, t, d), **options)
    final_state = torch.empty((b, h, m, d), **options)
    starts = torch.empty((b * h, nc, m, d), **options)
    w = torch.empty((b * h, nc, c, m), **options)
    k_tilde = torch.empty((b * h, nc, c, m), **options)
    p_inc = torch.empty((b * h, nc, c), **options)
    writes = torch.empty((b * h, nc, c, d), **options)
    warps = shared._warps(bm, bd)
    launch = dict(num_warps=warps, enable_fp_fusion=True)

    with torch.cuda.device(key.device):
        _prepare_wu_gated[shared._chunk_grid(b * h, nc)](
            k_c, v_c, g_c, gam_c, w, k_tilde, p_inc, writes, p_inc, T=t, NC=nc,
            M=m, D=d, C=c, NT=nt, BM=bm, BD=bd, BC=bc, SAVE_TINV=False,
            num_warps=shared._warps(bc, max(bm, bd)), enable_fp_fusion=True)
        _boundary_forward_gated[(b * h, nt)](
            k_tilde, w, writes, p_inc, starts, init, final_state, T=t, NC=nc,
            M=m, D=d, C=c, BM=bm, BD=bd, BC=bc,
            HAS_INITIAL=has_initial, WRITE_FINAL=True, **launch)
        _local_forward_gated[shared._chunk_grid(b * h, nc, nt)](
            k_c, q_c, gam_c, writes, tau_c, starts, y, T=t, NC=nc,
            M=m, D=d, H=h, C=c, BM=bm, BD=bd, **launch)
    return y, final_state
