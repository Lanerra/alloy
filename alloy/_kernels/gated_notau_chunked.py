"""No-tau UT/WY chunked gated delta-field kernels + zero-scratch chunkwise GEMM forward/backward."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import triton
import triton.language as tl

from . import chunked as _chunked_mod
from .gated_recompute_chunked import (
    _allocation_plan,
    _block_doubling_inv,
    _boundary_backward_gated,
    _boundary_forward_gated,
    _chunk_decay_scan,
    _prepare_wu_gated,
)


def _prepare_dy_notau(dy, expected_shape, device):
    if not isinstance(dy, torch.Tensor):
        raise TypeError('dy must be a tensor')
    if dy.shape != expected_shape:
        raise ValueError('dy shape must match value shape')
    if dy.device != device:
        raise ValueError('dy must be on the same CUDA device as inputs')
    if not dy.is_floating_point():
        raise ValueError('dy must be a floating-point tensor')
    if dy.dtype != torch.float32:
        dy = dy.to(dtype=torch.float32)
    return dy.contiguous()


def _validate_gate_scale(gate_scale, *, heads: int | None = None, device=None):
    if isinstance(gate_scale, torch.Tensor):
        if gate_scale.requires_grad:
            raise ValueError('learnable tensor gate_scale is unsupported because d_gate_scale is not implemented')
        if gate_scale.ndim != 1 or (heads is not None and gate_scale.shape[0] != heads):
            raise ValueError(f'tensor gate_scale must have shape ({heads},)')
        if device is not None and gate_scale.device != device:
            raise ValueError('tensor gate_scale must be on the same CUDA device as inputs')
        if not torch.cuda.is_current_stream_capturing():
            if not bool(torch.isfinite(gate_scale).all()) or not bool((gate_scale > 0.0).all()):
                raise ValueError('tensor gate_scale must be strictly positive and finite')
        return gate_scale.to(dtype=torch.float32).contiguous()
    if isinstance(gate_scale, bool) or not isinstance(gate_scale, (int, float)):
        raise TypeError('gate_scale must be a positive finite float or 1D [H] tensor')
    scale = float(gate_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError('gate_scale must be a positive finite float')
    return scale


def source_paths():
    """Return pinned source files for runtime integrity verification."""
    here = Path(__file__).resolve()
    return [here, (here.parent / 'gated_recompute_chunked.py').resolve()]


@triton.jit(do_not_specialize=['T', 'NC'])
def _local_forward_notau(K, Q, Gamma, Writes, Starts, Y, T, NC,
                         M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                         BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr):
    """Chunkwise matmul forward read without Haar soft-thresholding."""
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64

    ci = tl.arange(0, BC)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    tick = chunk * C + ci
    valid = (ci < C) & (tick < T64)
    mmask = mi < M
    dmask = di < D

    s0 = tl.load(
        Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :],
        mmask[:, None] & dmask[None, :],
        other=0.,
    )
    q_mat = tl.load(
        Q + (bh * T64 + tick[:, None]) * M + mi[None, :],
        valid[:, None] & mmask[None, :],
        other=0.,
    )
    k_mat = tl.load(
        K + (bh * T64 + tick[:, None]) * M + mi[None, :],
        valid[:, None] & mmask[None, :],
        other=0.,
    )
    w_mat = tl.load(
        Writes + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :],
        valid[:, None] & dmask[None, :],
        other=0.,
    )
    gam = tl.load(Gamma + bh * T64 + tick, valid, other=1.)

    # Strict-lower decay factor G_strict[i, j] = prod_{l=j+1}^{i-1} gam[l], 0 for i <= j
    # Prefix before-write factor p_before[i] = prod_{l=0}^{i-1} gam[l]
    z_inc, z_before, cs_inc, cs_before, _, _ = _chunk_decay_scan(gam, ci, C)
    p_before = tl.where(z_before == 0, tl.exp(tl.where(z_before == 0, cs_before, 0.0)), 0.0)
    in_strict = (ci[:, None] > ci[None, :]) & (z_before[:, None] == z_inc[None, :])
    G_strict = tl.where(in_strict, tl.exp(tl.where(in_strict, cs_before[:, None] - cs_inc[None, :], 0.0)), 0.0)

    q_s0 = tl.dot(q_mat, s0, input_precision='ieee') * p_before[:, None]
    attn = tl.dot(q_mat, tl.trans(k_mat), input_precision='ieee') * G_strict
    y = q_s0 + tl.dot(attn, w_mat, input_precision='ieee')

    tl.store(
        Y + (bh * T64 + tick[:, None]) * D + di[None, :],
        y,
        valid[:, None] & dmask[None, :],
    )


@triton.jit(do_not_specialize=['T', 'NC'])
def _local_summary_notau_gemm(K, Q, Gamma, W, Writes, Starts, DY,
                              Residual, DQPartial, T, NC,
                              M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                              NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                              BC: tl.constexpr):
    """Pure-GEMM per-chunk dq and exact forward-only Residual without serial loops."""
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64

    ci = tl.arange(0, BC)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    tick = chunk * C + ci
    valid = (ci < C) & (tick < T64)
    mmask = mi < M
    dmask = di < D
    mask = mmask[:, None] & dmask[None, :]

    s0 = tl.load(Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    k_c = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    q_c = tl.load(Q + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    w_c = tl.load(W + ((bh * NC64 + chunk) * C + ci[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    writes_c = tl.load(Writes + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    dy_c = tl.load(DY + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    gam = tl.load(Gamma + bh * T64 + tick, valid, other=1.)

    z_inc, z_before, cs_inc, cs_before, _, _ = _chunk_decay_scan(gam, ci, C)
    p_before = tl.where(z_before == 0, tl.exp(tl.where(z_before == 0, cs_before, 0.0)), 0.0)
    in_strict = (ci[:, None] > ci[None, :]) & (z_before[:, None] == z_inc[None, :])
    G_strict = tl.where(in_strict, tl.exp(tl.where(in_strict, cs_before[:, None] - cs_inc[None, :], 0.0)), 0.0)

    dq_c = p_before[:, None] * tl.dot(dy_c, tl.trans(s0), input_precision='ieee')
    if C > 1:
        dy_w = tl.dot(dy_c, tl.trans(writes_c), input_precision='ieee') * G_strict
        dq_c = dq_c + tl.dot(dy_w, k_c, input_precision='ieee')
    tl.store(DQPartial + ((bh * NT + tile) * T64 + tick[:, None]) * M + mi[None, :],
             dq_c, valid[:, None] & mmask[None, :])

    q_scaled = p_before[:, None] * q_c
    res = tl.dot(tl.trans(q_scaled), dy_c, input_precision='ieee')
    if C > 1:
        attn = tl.dot(q_c, tl.trans(k_c), input_precision='ieee') * G_strict
        d_writes_local = tl.dot(tl.trans(attn), dy_c, input_precision='ieee')
        res = res - tl.dot(tl.trans(w_c), d_writes_local, input_precision='ieee')
    tl.store(Residual + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], res, mask)


@triton.jit(do_not_specialize=['T', 'NC'])
def _chunk_bwd_notau_dv_dg(K, Q, V, G, Gamma, Writes, Starts, DY, Terminals,
                           DV, DGPartial, T, NC,
                           M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                           NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                           BC: tl.constexpr):
    """Zero-scratch, chunk-parallel GEMM backward pass A: compute DV (= u_adj) and DGPartial."""
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64

    ci = tl.arange(0, BC)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    tick = chunk * C + ci
    valid = (ci < C) & (tick < T64)
    mmask = mi < M
    dmask = di < D
    mask = mmask[:, None] & dmask[None, :]

    lam = tl.load(Terminals + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    k_c = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    q_c = tl.load(Q + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    dy_c = tl.load(DY + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    g_c = tl.load(G + bh * T64 + tick, valid, other=0.)
    gam = tl.load(Gamma + bh * T64 + tick, valid, other=1.)

    z_inc, z_before, cs_inc, cs_before, z_last, cs_last = _chunk_decay_scan(gam, ci, C)
    p_inc = tl.where(z_inc == 0, tl.exp(tl.where(z_inc == 0, cs_inc, 0.0)), 0.0)
    in_kt = z_last == z_inc
    kt_scale = tl.where(in_kt, tl.exp(tl.where(in_kt, cs_last - cs_inc, 0.0)), 0.0)

    d_writes = kt_scale[:, None] * tl.dot(k_c, lam, input_precision='ieee')
    if C > 1:
        in_strict = (ci[:, None] > ci[None, :]) & (z_before[:, None] == z_inc[None, :])
        G_strict = tl.where(in_strict, tl.exp(tl.where(in_strict, cs_before[:, None] - cs_inc[None, :], 0.0)), 0.0)
        attn = tl.dot(q_c, tl.trans(k_c), input_precision='ieee') * G_strict
        d_writes = d_writes + tl.dot(tl.trans(attn), dy_c, input_precision='ieee')

    raw_norm = tl.sum(k_c * k_c, axis=1)
    norm = tl.maximum(raw_norm, 1.1754943508222875e-38)
    inv_norm = 1.0 / norm
    active = valid & (raw_norm >= 1.1754943508222875e-38)
    alpha = tl.where(active, g_c * inv_norm, 0.0)

    gram_kk = tl.dot(k_c, tl.trans(k_c), input_precision='ieee')
    if C > 1:
        in_sa = (ci[:, None] > ci[None, :]) & (z_inc[:, None] == z_inc[None, :])
        G_sa = tl.where(in_sa, tl.exp(tl.where(in_sa, cs_inc[:, None] - cs_inc[None, :], 0.0)), 0.0)
        A = (alpha[:, None] * G_sa) * gram_kk
        tinv = _block_doubling_inv(A, ci, C)
        a_adj = tl.dot(tl.trans(tinv), d_writes, input_precision='ieee')
    else:
        a_adj = d_writes

    # A skipped write depends on neither V nor G. Mask before the gate reduction.
    a_adj = tl.where(active[:, None], a_adj, 0.0)
    u_adj = alpha[:, None] * a_adj
    tl.store(DV + (bh * T64 + tick[:, None]) * D + di[None, :],
             u_adj, valid[:, None] & dmask[None, :])

    v_c = tl.load(V + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    s0 = tl.load(Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    err_c = v_c - p_inc[:, None] * tl.dot(k_c, s0, input_precision='ieee')
    if C > 1:
        writes_c = tl.load(Writes + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
        err_c = err_c - tl.dot(gram_kk * G_sa, writes_c, input_precision='ieee')

    z_c = tl.sum(a_adj * err_c, axis=1)
    dg_c = tl.where(valid, z_c * inv_norm, 0.0)
    tl.store(DGPartial + (bh * NT + tile) * T64 + tick, dg_c, valid)


@triton.jit(do_not_specialize=['T', 'NC'])
def _chunk_bwd_notau_dv_aw(K, Q, G, Gamma, Writes, Tinv, DY, Terminals,
                            DV, AWPartial, T, NC,
                            M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                            NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                            BC: tl.constexpr):
    """Gram-free ReWY backward pass A: compute DV (= u_adj) and division-free AWPartial (= a_adj . Writes)."""
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64

    ci = tl.arange(0, BC)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    tick = chunk * C + ci
    valid = (ci < C) & (tick < T64)
    mmask = mi < M
    dmask = di < D
    mask = mmask[:, None] & dmask[None, :]

    lam = tl.load(Terminals + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    k_c = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    q_c = tl.load(Q + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    dy_c = tl.load(DY + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    g_c = tl.load(G + bh * T64 + tick, valid, other=0.)
    gam = tl.load(Gamma + bh * T64 + tick, valid, other=1.)

    z_inc, z_before, cs_inc, cs_before, z_last, cs_last = _chunk_decay_scan(gam, ci, C)
    in_kt = z_last == z_inc
    kt_scale = tl.where(in_kt, tl.exp(tl.where(in_kt, cs_last - cs_inc, 0.0)), 0.0)

    d_writes = kt_scale[:, None] * tl.dot(k_c, lam, input_precision='ieee')
    if C > 1:
        in_strict = (ci[:, None] > ci[None, :]) & (z_before[:, None] == z_inc[None, :])
        G_strict = tl.where(in_strict, tl.exp(tl.where(in_strict, cs_before[:, None] - cs_inc[None, :], 0.0)), 0.0)
        attn = tl.dot(q_c, tl.trans(k_c), input_precision='ieee') * G_strict
        d_writes = d_writes + tl.dot(tl.trans(attn), dy_c, input_precision='ieee')

    raw_norm = tl.sum(k_c * k_c, axis=1)
    norm = tl.maximum(raw_norm, 1.1754943508222875e-38)
    alpha = tl.where(valid & (raw_norm >= 1.1754943508222875e-38), g_c / norm, 0.0)

    if C > 1:
        tinv_mask = (ci[:, None] < C) & (ci[None, :] < C)
        tinv = tl.load(
            Tinv + ((bh * NC64 + chunk) * C + ci[:, None]) * C + ci[None, :],
            tinv_mask,
            other=0.,
        )
        a_adj = tl.dot(tl.trans(tinv), d_writes, input_precision='ieee')
    else:
        a_adj = d_writes

    u_adj = alpha[:, None] * a_adj
    tl.store(DV + (bh * T64 + tick[:, None]) * D + di[None, :],
             u_adj, valid[:, None] & dmask[None, :])

    writes_c = tl.load(Writes + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :],
                       valid[:, None] & dmask[None, :], other=0.)
    aw_c = tl.where(valid, tl.sum(a_adj * writes_c, axis=1), 0.0)
    tl.store(AWPartial + (bh * NT + tile) * T64 + tick, aw_c, valid)


@triton.jit(do_not_specialize=['T', 'NC'])
def _chunk_bwd_notau_dk_dgam(K, Q, G, Gamma, Writes, Starts, DY, Terminals,
                              DV, DGPartial, DKPartial, DGammaPartial, InvScalePtr,
                              T, NC, H,
                              M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                              NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                              BC: tl.constexpr,
                              LOGIT_FUSION: tl.constexpr = False,
                              INV_GATE_SCALE: tl.constexpr = 1.0,
                              HAS_HEAD_SCALE: tl.constexpr = False):
    """Zero-scratch, chunk-parallel GEMM backward pass B: compute DKPartial and DGammaPartial."""
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64

    ci = tl.arange(0, BC)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    tick = chunk * C + ci
    valid = (ci < C) & (tick < T64)
    mmask = mi < M
    dmask = di < D
    mask = mmask[:, None] & dmask[None, :]
    row_base = (bh * NT + tile) * T64 + tick

    s0 = tl.load(Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    lam = tl.load(Terminals + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    k_c = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    q_c = tl.load(Q + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    dy_c = tl.load(DY + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    writes_c = tl.load(Writes + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    u_adj = tl.load(DV + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    g_c = tl.load(G + bh * T64 + tick, valid, other=0.)
    gam = tl.load(Gamma + bh * T64 + tick, valid, other=1.)
    dg_c = tl.load(DGPartial + row_base, valid, other=0.)

    z_inc, z_before, cs_inc, cs_before, z_last, cs_last = _chunk_decay_scan(gam, ci, C)
    p_inc = tl.where(z_inc == 0, tl.exp(tl.where(z_inc == 0, cs_inc, 0.0)), 0.0)
    p_before = tl.where(z_before == 0, tl.exp(tl.where(z_before == 0, cs_before, 0.0)), 0.0)
    in_kt = z_last == z_inc
    kt_scale = tl.where(in_kt, tl.exp(tl.where(in_kt, cs_last - cs_inc, 0.0)), 0.0)

    in_mat = (ci[:, None] >= ci[None, :]) & (z_inc[:, None] == z_inc[None, :])
    G_mat = tl.where(in_mat, tl.exp(tl.where(in_mat, cs_inc[:, None] - cs_inc[None, :], 0.0)), 0.0)
    G_sa = tl.where(ci[:, None] > ci[None, :], G_mat, 0.0)
    in_strict = (ci[:, None] > ci[None, :]) & (z_before[:, None] == z_inc[None, :])
    G_strict = tl.where(in_strict, tl.exp(tl.where(in_strict, cs_before[:, None] - cs_inc[None, :], 0.0)), 0.0)

    raw_norm = tl.sum(k_c * k_c, axis=1)
    norm = tl.maximum(raw_norm, 1.1754943508222875e-38)
    if LOGIT_FUSION:
        # DGPartial holds aw_c = a_adj . Writes_c; dn_c = -aw_c / norm avoids dividing by g_c or (1 - g_c / c).
        dn_c = tl.where(valid & (raw_norm >= 1.1754943508222875e-38), -dg_c / norm, 0.0)
        inv_sc = tl.load(InvScalePtr + (bh % tl.cast(H, tl.int64))) if HAS_HEAD_SCALE else INV_GATE_SCALE
        dz_c = tl.where(valid, dg_c * (1.0 - g_c * inv_sc), 0.0)
        tl.store(DGPartial + row_base, dz_c, valid)
    else:
        alpha = tl.where(valid, g_c / norm, 0.0)
        dn_c = tl.where(valid & (raw_norm >= 1.1754943508222875e-38), -alpha * dg_c, 0.0)

    w_dy = tl.dot(writes_c, tl.trans(dy_c), input_precision='ieee')
    w_u = tl.dot(writes_c, tl.trans(u_adj), input_precision='ieee')

    dk_c = (
        kt_scale[:, None] * tl.dot(writes_c, tl.trans(lam), input_precision='ieee')
        - p_inc[:, None] * tl.dot(u_adj, tl.trans(s0), input_precision='ieee')
        + 2.0 * k_c * dn_c[:, None]
    )
    if C > 1:
        dk_c = (
            dk_c
            + tl.dot(w_dy * tl.trans(G_strict), q_c, input_precision='ieee')
            - tl.dot(w_u * tl.trans(G_sa) + tl.trans(w_u) * G_sa, k_c, input_precision='ieee')
        )
    tl.store(DKPartial + row_base[:, None] * M + mi[None, :],
             dk_c, valid[:, None] & mmask[None, :])

    lam_s0 = tl.sum(lam * s0)
    q_s0_dy = tl.sum(tl.dot(q_c, s0, input_precision='ieee') * dy_c, axis=1)
    k_s0_u = tl.sum(tl.dot(k_c, s0, input_precision='ieee') * u_adj, axis=1)
    part_a = p_before * (
        kt_scale * lam_s0
        + tl.sum(G_strict * q_s0_dy[:, None], axis=0)
        - tl.sum(G_mat * k_s0_u[:, None], axis=0)
    )
    k_lam_w = tl.sum(tl.dot(k_c, lam, input_precision='ieee') * writes_c, axis=1)
    part_b = kt_scale * tl.sum(G_strict * k_lam_w[None, :], axis=1)
    if C > 1:
        M_q = tl.dot(q_c, tl.trans(k_c), input_precision='ieee') * tl.trans(w_dy)
        M_k = tl.dot(k_c, tl.trans(k_c), input_precision='ieee') * tl.trans(w_u)
        H_q = tl.dot(tl.trans(G_strict), M_q, input_precision='ieee')
        H_k = tl.dot(tl.trans(G_mat), M_k, input_precision='ieee')
        part_cd = tl.sum((H_q - H_k) * G_strict, axis=1)
    else:
        part_cd = 0.0
    dgam_c = part_a + part_b + part_cd
    tl.store(DGammaPartial + row_base, dgam_c, valid)


@triton.jit(do_not_specialize=['T', 'NC'])
def _chunk_bwd_notau_dk(K, Q, G, Gamma, Writes, Starts, DY, Terminals,
                        DV, DGPartial, DKPartial, InvScalePtr, T, NC, H,
                        M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                        NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                        BC: tl.constexpr,
                        LOGIT_FUSION: tl.constexpr = False,
                        INV_GATE_SCALE: tl.constexpr = 1.0,
                        HAS_HEAD_SCALE: tl.constexpr = False):
    """Lightweight GEMM backward pass for DKPartial (used for C > 32 to fit smem)."""
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64

    ci = tl.arange(0, BC)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    tick = chunk * C + ci
    valid = (ci < C) & (tick < T64)
    mmask = mi < M
    dmask = di < D
    mask = mmask[:, None] & dmask[None, :]
    row_base = (bh * NT + tile) * T64 + tick

    s0 = tl.load(Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    lam = tl.load(Terminals + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    k_c = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    q_c = tl.load(Q + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    dy_c = tl.load(DY + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    writes_c = tl.load(Writes + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    u_adj = tl.load(DV + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    g_c = tl.load(G + bh * T64 + tick, valid, other=0.)
    gam = tl.load(Gamma + bh * T64 + tick, valid, other=1.)
    dg_c = tl.load(DGPartial + row_base, valid, other=0.)

    z_inc, z_before, cs_inc, cs_before, z_last, cs_last = _chunk_decay_scan(gam, ci, C)
    p_inc = tl.where(z_inc == 0, tl.exp(tl.where(z_inc == 0, cs_inc, 0.0)), 0.0)
    in_kt = z_last == z_inc
    kt_scale = tl.where(in_kt, tl.exp(tl.where(in_kt, cs_last - cs_inc, 0.0)), 0.0)

    raw_norm = tl.sum(k_c * k_c, axis=1)
    norm = tl.maximum(raw_norm, 1.1754943508222875e-38)
    if LOGIT_FUSION:
        dn_c = tl.where(valid & (raw_norm >= 1.1754943508222875e-38), -dg_c / norm, 0.0)
        inv_sc = tl.load(InvScalePtr + (bh % tl.cast(H, tl.int64))) if HAS_HEAD_SCALE else INV_GATE_SCALE
        dz_c = tl.where(valid, dg_c * (1.0 - g_c * inv_sc), 0.0)
        tl.store(DGPartial + row_base, dz_c, valid)
    else:
        alpha = tl.where(valid, g_c / norm, 0.0)
        dn_c = tl.where(valid & (raw_norm >= 1.1754943508222875e-38), -alpha * dg_c, 0.0)

    dk_c = (
        kt_scale[:, None] * tl.dot(writes_c, tl.trans(lam), input_precision='ieee')
        - p_inc[:, None] * tl.dot(u_adj, tl.trans(s0), input_precision='ieee')
        + 2.0 * k_c * dn_c[:, None]
    )
    if C > 1:
        in_strict = (ci[:, None] > ci[None, :]) & (z_before[:, None] == z_inc[None, :])
        G_strict = tl.where(in_strict, tl.exp(tl.where(in_strict, cs_before[:, None] - cs_inc[None, :], 0.0)), 0.0)
        w_dy = tl.dot(writes_c, tl.trans(dy_c), input_precision='ieee')
        dk_c = dk_c + tl.dot(w_dy * tl.trans(G_strict), q_c, input_precision='ieee')

        in_sa = (ci[:, None] > ci[None, :]) & (z_inc[:, None] == z_inc[None, :])
        G_sa = tl.where(in_sa, tl.exp(tl.where(in_sa, cs_inc[:, None] - cs_inc[None, :], 0.0)), 0.0)
        w_u = tl.dot(writes_c, tl.trans(u_adj), input_precision='ieee')
        dk_c = dk_c - tl.dot(w_u * tl.trans(G_sa) + tl.trans(w_u) * G_sa, k_c, input_precision='ieee')
    tl.store(DKPartial + row_base[:, None] * M + mi[None, :],
             dk_c, valid[:, None] & mmask[None, :])


@triton.jit(do_not_specialize=['T', 'NC'])
def _chunk_bwd_notau_dgam(K, Q, Gamma, Writes, Starts, DY, Terminals,
                          DV, DGammaPartial, T, NC,
                          M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                          NT: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                          BC: tl.constexpr):
    """Lightweight GEMM backward pass for DGammaPartial (used for C > 32 to fit smem)."""
    pid = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    T64 = tl.cast(T, tl.int64)
    NC64 = tl.cast(NC, tl.int64)
    bh = pid // NC64
    chunk = pid % NC64

    ci = tl.arange(0, BC)
    mi = tl.arange(0, BM)
    di = tile * BD + tl.arange(0, BD)
    tick = chunk * C + ci
    valid = (ci < C) & (tick < T64)
    mmask = mi < M
    dmask = di < D
    mask = mmask[:, None] & dmask[None, :]
    row_base = (bh * NT + tile) * T64 + tick

    s0 = tl.load(Starts + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    lam = tl.load(Terminals + ((bh * NC64 + chunk) * M + mi[:, None]) * D + di[None, :], mask, other=0.)
    k_c = tl.load(K + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    q_c = tl.load(Q + (bh * T64 + tick[:, None]) * M + mi[None, :], valid[:, None] & mmask[None, :], other=0.)
    dy_c = tl.load(DY + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    writes_c = tl.load(Writes + ((bh * NC64 + chunk) * C + ci[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    gam = tl.load(Gamma + bh * T64 + tick, valid, other=1.)

    z_inc, z_before, cs_inc, cs_before, z_last, cs_last = _chunk_decay_scan(gam, ci, C)
    p_before = tl.where(z_before == 0, tl.exp(tl.where(z_before == 0, cs_before, 0.0)), 0.0)
    in_kt = z_last == z_inc
    kt_scale = tl.where(in_kt, tl.exp(tl.where(in_kt, cs_last - cs_inc, 0.0)), 0.0)

    in_strict = (ci[:, None] > ci[None, :]) & (z_before[:, None] == z_inc[None, :])
    G_strict = tl.where(in_strict, tl.exp(tl.where(in_strict, cs_before[:, None] - cs_inc[None, :], 0.0)), 0.0)

    lam_s0 = tl.sum(lam * s0)
    q_s0_dy = tl.sum(tl.dot(q_c, s0, input_precision='ieee') * dy_c, axis=1)
    k_lam_w = tl.sum(tl.dot(k_c, lam, input_precision='ieee') * writes_c, axis=1)
    dgam_c = (
        p_before * (kt_scale * lam_s0 + tl.sum(G_strict * q_s0_dy[:, None], axis=0))
        + kt_scale * tl.sum(G_strict * k_lam_w[None, :], axis=1)
    )
    if C > 1:
        M_q = tl.dot(q_c, tl.trans(k_c), input_precision='ieee') * tl.dot(dy_c, tl.trans(writes_c), input_precision='ieee')
        H_q = tl.dot(tl.trans(G_strict), M_q, input_precision='ieee')
        dgam_c = dgam_c + tl.sum(H_q * G_strict, axis=1)

    u_adj = tl.load(DV + (bh * T64 + tick[:, None]) * D + di[None, :], valid[:, None] & dmask[None, :], other=0.)
    in_mat = (ci[:, None] >= ci[None, :]) & (z_inc[:, None] == z_inc[None, :])
    G_mat = tl.where(in_mat, tl.exp(tl.where(in_mat, cs_inc[:, None] - cs_inc[None, :], 0.0)), 0.0)
    k_s0_u = tl.sum(tl.dot(k_c, s0, input_precision='ieee') * u_adj, axis=1)
    dgam_c = dgam_c - p_before * tl.sum(G_mat * k_s0_u[:, None], axis=0)
    if C > 1:
        M_k = tl.dot(k_c, tl.trans(k_c), input_precision='ieee') * tl.dot(u_adj, tl.trans(writes_c), input_precision='ieee')
        H_k = tl.dot(tl.trans(G_mat), M_k, input_precision='ieee')
        dgam_c = dgam_c - tl.sum(H_k * G_strict, axis=1)
    tl.store(DGammaPartial + row_base, dgam_c, valid)


def _run_notau_forward(key, query, value, gate, decay, chunk_size, block_d, *, save_tinv: bool):
    b, h, t, m = key.shape
    d = value.shape[-1]
    plan = _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
    c, bd, nc, nt = plan['chunk_size'], plan['block_d'], plan['chunks'], plan['tiles']
    bm = max(16, triton.next_power_of_2(m))
    bc = max(16, triton.next_power_of_2(c))
    shared = _chunked_mod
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
    store_tinv = save_tinv and c > 1
    tinv = torch.empty((b * h, nc, c, c), **options) if store_tinv else torch.empty((0,), **options)
    warps = shared._warps(bm, bd)
    gemm_warps = shared._warps(bc, max(bm, bd))
    launch = dict(num_warps=warps, enable_fp_fusion=True)

    with torch.cuda.device(key.device):
        _prepare_wu_gated[wu_grid](
            key, value, gate, decay, w, k_tilde, p_inc, writes,
            tinv if store_tinv else p_inc, T=t, NC=nc,
            M=m, D=d, C=c, NT=nt, BM=bm, BD=bd, BC=bc, SAVE_TINV=store_tinv,
            num_warps=gemm_warps, enable_fp_fusion=True)
        _boundary_forward_gated[(b * h, nt)](
            k_tilde, w, writes, p_inc, starts, starts, starts, T=t, NC=nc,
            M=m, D=d, C=c, BM=bm, BD=bd, BC=bc,
            HAS_INITIAL=False, WRITE_FINAL=False, **launch)
        _local_forward_notau[local_grid](
            key, query, decay, writes, starts, y, T=t, NC=nc,
            M=m, D=d, C=c, BM=bm, BD=bd, BC=bc,
            num_warps=gemm_warps, num_stages=1, enable_fp_fusion=True)

    return y, starts, w, k_tilde, p_inc, writes, tinv, c, bd


def _run_notau_backward(key, query, gate, decay, starts, w, k_tilde, p_inc, writes, dy,
                        *, chunk_size, block_d, value=None, tinv=None, inv_gate_scale=None):
    shared = _chunked_mod
    b, h, t, m = key.shape
    d = writes.shape[-1]
    dy = _prepare_dy_notau(dy, (b, h, t, d), key.device)
    plan = _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
    c, bd, nc, nt = plan['chunk_size'], plan['block_d'], plan['chunks'], plan['tiles']
    bm = max(16, triton.next_power_of_2(m))
    bc = max(16, triton.next_power_of_2(c))
    shared._check_grid_x(b * h, 'boundary grid.x')
    chunk_grid = shared._chunk_grid(b * h, nc, nt)
    options = dict(device=key.device, dtype=torch.float32)

    residual = torch.empty((b * h, nc, m, d), **options)
    terminals = torch.empty((b * h, nc, m, d), **options)

    dv = torch.empty((b, h, t, d), **options)
    dk, dq, dg, dgam = [torch.empty_like(x) for x in (key, query, gate, decay)]
    if nt == 1:
        dkp, dqp, dgp, dgamp = dk, dq, dg, dgam
    else:
        dkp = torch.empty((b * h, nt, t, m), **options)
        dqp = torch.empty_like(dkp)
        dgp = torch.empty((b * h, nt, t), **options)
        dgamp = torch.empty_like(dgp)

    warps = shared._warps(bm, bd)
    gemm_warps = shared._warps(bc, max(bm, bd))
    bwd_gemm_warps = 8 if bc >= 32 else gemm_warps
    launch = dict(num_warps=warps, enable_fp_fusion=True)
    logit_fusion = inv_gate_scale is not None
    has_head_scale = logit_fusion and isinstance(inv_gate_scale, torch.Tensor)
    inv_scale = 1.0 if (not logit_fusion or has_head_scale) else float(inv_gate_scale)
    inv_scale_ptr = inv_gate_scale if has_head_scale else gate

    with torch.cuda.device(key.device):
        _local_summary_notau_gemm[chunk_grid](
            key, query, decay, w, writes, starts, dy,
            residual, dqp, T=t, NC=nc, M=m, D=d, C=c, NT=nt,
            BM=bm, BD=bd, BC=bc, num_warps=gemm_warps, num_stages=1, enable_fp_fusion=True)
        _boundary_backward_gated[(b * h, nt)](
            k_tilde, w, p_inc, residual, terminals, T=t, NC=nc,
            M=m, D=d, C=c, BM=bm, BD=bd, BC=bc, **launch)
        del residual
        if logit_fusion:
            _chunk_bwd_notau_dv_aw[chunk_grid](
                key, query, gate, decay, writes, tinv if c > 1 else p_inc, dy, terminals,
                dv, dgp,
                T=t, NC=nc, M=m, D=d, C=c, NT=nt,
                BM=bm, BD=bd, BC=bc, num_warps=bwd_gemm_warps, num_stages=1, enable_fp_fusion=True)
        else:
            _chunk_bwd_notau_dv_dg[chunk_grid](
                key, query, value, gate, decay, writes, starts, dy, terminals,
                dv, dgp,
                T=t, NC=nc, M=m, D=d, C=c, NT=nt,
                BM=bm, BD=bd, BC=bc, num_warps=bwd_gemm_warps, num_stages=1, enable_fp_fusion=True)
        if c <= 32:
            _chunk_bwd_notau_dk_dgam[chunk_grid](
                key, query, gate, decay, writes, starts, dy, terminals,
                dv, dgp, dkp, dgamp, inv_scale_ptr,
                T=t, NC=nc, H=h, M=m, D=d, C=c, NT=nt,
                BM=bm, BD=bd, BC=bc,
                LOGIT_FUSION=logit_fusion, INV_GATE_SCALE=inv_scale,
                HAS_HEAD_SCALE=has_head_scale,
                num_warps=bwd_gemm_warps, num_stages=1, enable_fp_fusion=True)
        else:
            _chunk_bwd_notau_dk[chunk_grid](
                key, query, gate, decay, writes, starts, dy, terminals,
                dv, dgp, dkp, inv_scale_ptr,
                T=t, NC=nc, H=h, M=m, D=d, C=c, NT=nt,
                BM=bm, BD=bd, BC=bc,
                LOGIT_FUSION=logit_fusion, INV_GATE_SCALE=inv_scale,
                HAS_HEAD_SCALE=has_head_scale,
                num_warps=bwd_gemm_warps, num_stages=1, enable_fp_fusion=True)
            _chunk_bwd_notau_dgam[chunk_grid](
                key, query, decay, writes, starts, dy, terminals,
                dv, dgamp,
                T=t, NC=nc, M=m, D=d, C=c, NT=nt,
                BM=bm, BD=bd, BC=bc, num_warps=bwd_gemm_warps, num_stages=1, enable_fp_fusion=True)
        del terminals
        if nt > 1:
            for partial, out, inner in ((dkp, dk, t * m), (dqp, dq, t * m), (dgp, dg, t), (dgamp, dgam, t)):
                grid_n = triton.cdiv(b * h * inner, 128)
                shared._check_grid_x(grid_n, 'reduce_tiles grid.x')
                shared._reduce_tiles[(grid_n,)](
                    partial, out, N=b * h * inner, INNER=inner, NT=nt, BLOCK=128,
                    num_warps=4, enable_fp_fusion=True)
    return dk, dq, dv, dg, dgam


class _GatedNoTauRecomputeChunked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, query, value, gate, decay, chunk_size, block_d):
        y, starts, w, k_tilde, p_inc, writes, _, c, bd = _run_notau_forward(
            key, query, value, gate, decay, chunk_size, block_d, save_tinv=False)
        ctx.save_for_backward(key, query, value, gate, decay, starts, w, k_tilde, p_inc, writes)
        ctx.chunk_size = c
        ctx.block_d = bd
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        key, query, value, gate, decay, starts, w, k_tilde, p_inc, writes = ctx.saved_tensors
        dk, dq, dv, dg, dgam = _run_notau_backward(
            key, query, gate, decay, starts, w, k_tilde, p_inc, writes, dy,
            chunk_size=ctx.chunk_size, block_d=ctx.block_d, value=value,
        )
        return dk, dq, dv, dg, dgam, None, None


def _recompute_notau_wu_and_starts(
    key, value, gate, decay, chunk_size, block_d, *, save_tinv: bool, recompute_starts: bool,
):
    b, h, t, m = key.shape
    d = value.shape[-1]
    plan = _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
    c, bd, nc, nt = plan['chunk_size'], plan['block_d'], plan['chunks'], plan['tiles']
    bm = max(16, triton.next_power_of_2(m))
    bc = max(16, triton.next_power_of_2(c))
    shared = _chunked_mod
    shared._check_grid_x(b * h, 'boundary grid.x')
    wu_grid = shared._chunk_grid(b * h, nc)
    options = dict(device=key.device, dtype=torch.float32)

    w = torch.empty((b * h, nc, c, m), **options)
    k_tilde = torch.empty((b * h, nc, c, m), **options)
    p_inc = torch.empty((b * h, nc, c), **options)
    writes = torch.empty((b * h, nc, c, d), **options)
    store_tinv = save_tinv and c > 1
    tinv = torch.empty((b * h, nc, c, c), **options) if store_tinv else torch.empty((0,), **options)
    starts = torch.empty((b * h, nc, m, d), **options) if recompute_starts else None
    warps = shared._warps(bm, bd)
    gemm_warps = shared._warps(bc, max(bm, bd))
    launch = dict(num_warps=warps, enable_fp_fusion=True)

    with torch.cuda.device(key.device):
        _prepare_wu_gated[wu_grid](
            key, value, gate, decay, w, k_tilde, p_inc, writes,
            tinv if store_tinv else p_inc, T=t, NC=nc,
            M=m, D=d, C=c, NT=nt, BM=bm, BD=bd, BC=bc, SAVE_TINV=store_tinv,
            num_warps=gemm_warps, enable_fp_fusion=True)
        if recompute_starts:
            _boundary_forward_gated[(b * h, nt)](
                k_tilde, w, writes, p_inc, starts, starts, starts, T=t, NC=nc,
                M=m, D=d, C=c, BM=bm, BD=bd, BC=bc,
                HAS_INITIAL=False, WRITE_FINAL=False, **launch)
    return starts, w, k_tilde, p_inc, writes, tinv


class _GatedNoTauLogitRecomputeChunked(torch.autograd.Function):
    """Gram-free ReWY chunked autograd with division-free pre-sigmoid logit fusion."""

    @staticmethod
    def forward(ctx, key, query, value, gate_logit, decay, gate_scale, chunk_size, block_d, recompute_mode):
        if recompute_mode not in ('none', 'wu', 'all'):
            raise ValueError(f'unsupported recompute_mode {recompute_mode!r}; expected none, wu, or all')
        sig = torch.sigmoid(gate_logit)
        if isinstance(gate_scale, torch.Tensor):
            gate = (sig * gate_scale[None, :, None]).contiguous()
            inv_gate_scale = (1.0 / gate_scale).contiguous()
        else:
            gate = (sig * gate_scale).contiguous() if gate_scale != 1.0 else sig.contiguous()
            inv_gate_scale = 1.0 / gate_scale
        y, starts, w, k_tilde, p_inc, writes, tinv, c, bd = _run_notau_forward(
            key, query, value, gate, decay, chunk_size, block_d, save_tinv=(recompute_mode == 'none'))
        has_tensor_scale = isinstance(inv_gate_scale, torch.Tensor)
        ctx.inv_gate_scale = None if has_tensor_scale else inv_gate_scale
        ctx.recompute_mode = recompute_mode
        ctx.chunk_size = c
        ctx.block_d = bd
        if recompute_mode == 'none':
            base = (key, query, gate, decay, starts, w, k_tilde, p_inc, writes, tinv)
        elif recompute_mode == 'wu':
            base = (key, query, value, gate, decay, starts, writes)
        else:
            base = (key, query, value, gate, decay)
        ctx.save_for_backward(*(base + ((inv_gate_scale,) if has_tensor_scale else ())))
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        if ctx.inv_gate_scale is None:
            *core, inv_gate_scale = saved
        else:
            core = list(saved)
            inv_gate_scale = ctx.inv_gate_scale
        if ctx.recompute_mode == 'none':
            key, query, gate, decay, starts, w, k_tilde, p_inc, writes, tinv = core
        elif ctx.recompute_mode == 'wu':
            key, query, value, gate, decay, starts, writes = core
            _, w, k_tilde, p_inc, _, tinv = _recompute_notau_wu_and_starts(
                key, value, gate, decay, ctx.chunk_size, ctx.block_d,
                save_tinv=True, recompute_starts=False,
            )
        else:
            key, query, value, gate, decay = core
            starts, w, k_tilde, p_inc, writes, tinv = _recompute_notau_wu_and_starts(
                key, value, gate, decay, ctx.chunk_size, ctx.block_d,
                save_tinv=True, recompute_starts=True,
            )
        dk, dq, dv, dz, dgam = _run_notau_backward(
            key, query, gate, decay, starts, w, k_tilde, p_inc, writes, dy,
            chunk_size=ctx.chunk_size, block_d=ctx.block_d, tinv=tinv,
            inv_gate_scale=inv_gate_scale,
        )
        return dk, dq, dv, dz, dgam, None, None, None, None


def _validate_notau_inputs(key, query, value, gate, decay):
    inputs = key, query, value, gate, decay
    if any(not isinstance(x, torch.Tensor) for x in inputs):
        raise TypeError('all gated field inputs must be tensors')
    if tuple(x.ndim for x in inputs) != (4, 4, 4, 3, 3):
        raise ValueError('K/Q/V rank4, gate/decay rank3 required')
    b, h, t, m = key.shape
    d = value.shape[-1]
    if query.shape != key.shape or value.shape[:3] != (b, h, t) or gate.shape != (b, h, t) or decay.shape != (b, h, t):
        raise ValueError('inconsistent gated field input shapes')
    if any(x.dtype != torch.float32 or x.device != key.device or x.device.type != 'cuda' for x in inputs):
        raise ValueError('all gated field inputs must be FP32 on the same CUDA device')
    return b, h, t, m, d


def fused_gated_delta_notau_read(key, query, value, gate, decay, *, chunk_size=32, block_d=None):
    """Exact gated delta forward/backward without soft-thresholding (post-sigmoid gate)."""
    b, h, t, m, d = _validate_notau_inputs(key, query, value, gate, decay)
    if t == 0:
        return value[:, :, :0].clone()
    _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
    return _GatedNoTauRecomputeChunked.apply(
        key.contiguous(), query.contiguous(), value.contiguous(),
        gate.contiguous(), decay.contiguous(), chunk_size, block_d,
    )


def fused_gated_delta_notau_logit_read(key, query, value, gate_logit, decay, *,
                                       gate_scale=1.0, chunk_size=32, block_d=None, recompute_mode='none'):
    """Gram-free ReWY gated delta forward/backward fused with g = gate_scale * sigmoid(gate_logit)."""
    if recompute_mode not in ('none', 'wu', 'all'):
        raise ValueError(f'unsupported recompute_mode {recompute_mode!r}; expected none, wu, or all')
    b, h, t, m, d = _validate_notau_inputs(key, query, value, gate_logit, decay)
    scale = _validate_gate_scale(gate_scale, heads=h, device=key.device)
    if t == 0:
        return value[:, :, :0].clone()
    _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
    return _GatedNoTauLogitRecomputeChunked.apply(
        key.contiguous(), query.contiguous(), value.contiguous(),
        gate_logit.contiguous(), decay.contiguous(), scale, chunk_size, block_d, recompute_mode,
    )


def fused_gated_delta_notau_stateful(key, query, value, gate, decay, *,
                                     initial_state=None, chunk_size=32, block_d=None):
    """No-grad gated chunked forward without soft-thresholding returning (reads, final_state)."""
    b, h, t, m, d = _validate_notau_inputs(key, query, value, gate, decay)
    options = dict(device=key.device, dtype=torch.float32)

    if initial_state is None:
        init = torch.empty((0,), **options)
        has_initial = False
    else:
        if initial_state.shape != (b, h, m, d) or initial_state.dtype != torch.float32 or initial_state.device != key.device:
            raise ValueError('invalid initial_state')
        init = initial_state.contiguous()
        has_initial = True

    if t == 0:
        y0 = torch.empty((b, h, 0, d), **options)
        s0 = init.clone() if has_initial else torch.zeros((b, h, m, d), **options)
        return y0, s0

    plan = _allocation_plan(b, h, t, m, d, chunk_size=chunk_size, block_d=block_d, device=key.device)
    c, bd, nc, nt = plan['chunk_size'], plan['block_d'], plan['chunks'], plan['tiles']
    bm = max(16, triton.next_power_of_2(m))
    bc = max(16, triton.next_power_of_2(c))
    shared = _chunked_mod

    k_c, q_c, v_c, g_c, gam_c = [x.contiguous() for x in (key, query, value, gate, decay)]
    y = torch.empty((b, h, t, d), **options)
    final_state = torch.empty((b, h, m, d), **options)
    starts = torch.empty((b * h, nc, m, d), **options)
    w = torch.empty((b * h, nc, c, m), **options)
    k_tilde = torch.empty((b * h, nc, c, m), **options)
    p_inc = torch.empty((b * h, nc, c), **options)
    writes = torch.empty((b * h, nc, c, d), **options)
    warps = shared._warps(bm, bd)
    gemm_warps = shared._warps(bc, max(bm, bd))
    launch = dict(num_warps=warps, enable_fp_fusion=True)

    with torch.cuda.device(key.device):
        _prepare_wu_gated[shared._chunk_grid(b * h, nc)](
            k_c, v_c, g_c, gam_c, w, k_tilde, p_inc, writes, p_inc, T=t, NC=nc,
            M=m, D=d, C=c, NT=nt, BM=bm, BD=bd, BC=bc, SAVE_TINV=False,
            num_warps=gemm_warps, enable_fp_fusion=True)
        _boundary_forward_gated[(b * h, nt)](
            k_tilde, w, writes, p_inc, starts, init, final_state, T=t, NC=nc,
            M=m, D=d, C=c, BM=bm, BD=bd, BC=bc,
            HAS_INITIAL=has_initial, WRITE_FINAL=True, **launch)
        _local_forward_notau[shared._chunk_grid(b * h, nc, nt)](
            k_c, q_c, gam_c, writes, starts, y, T=t, NC=nc,
            M=m, D=d, C=c, BM=bm, BD=bd, BC=bc,
            num_warps=gemm_warps, num_stages=1, enable_fp_fusion=True)
    return y, final_state


def fused_gated_delta_notau_logit_stateful(key, query, value, gate_logit, decay, *,
                                           gate_scale=1.0, initial_state=None,
                                           chunk_size=32, block_d=None):
    """No-grad gated chunked forward from pre-sigmoid gate_logit returning (reads, final_state)."""
    b, h, t, m, d = _validate_notau_inputs(key, query, value, gate_logit, decay)
    scale = _validate_gate_scale(gate_scale, heads=h, device=key.device)
    sig = torch.sigmoid(gate_logit)
    if isinstance(scale, torch.Tensor):
        gate = sig * scale[None, :, None]
    else:
        gate = sig * scale if scale != 1.0 else sig
    return fused_gated_delta_notau_stateful(
        key, query, value, gate, decay,
        initial_state=initial_state, chunk_size=chunk_size, block_d=block_d,
    )
