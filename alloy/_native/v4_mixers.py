"""Canonical Alloy v4.3 native operators: ShortGatedConvMixer, SWA32, RotaryFullAttention, GatedDeltaMultiDimField."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .. import field
from .global_attention import PackedAttention, bounded_attention, packed_attention, segmented_attention

DECAY_BIAS_SCHEDULE = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.2, 8.5)


def build_decay_bias_schedule(heads: int) -> tuple[float, ...]:
    """Return exact canonical 8-head decay biases or linear interpolation for any H >= 1."""
    h = int(heads)
    if h < 1:
        raise ValueError(f'heads must be >= 1, got {heads}')
    if h == len(DECAY_BIAS_SCHEDULE):
        return DECAY_BIAS_SCHEDULE
    if h == 1:
        return (5.0,)
    anchors = DECAY_BIAS_SCHEDULE
    n = len(anchors) - 1
    out = []
    for i in range(h):
        pos = i * n / (h - 1)
        lo = int(math.floor(pos))
        hi = min(n, lo + 1)
        frac = pos - lo
        out.append(float(anchors[lo] * (1.0 - frac) + anchors[hi] * frac))
    return tuple(out)


def _causal_dwconv4(
    u: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    conv_m1: torch.Tensor | None = None,
    conv_m2: torch.Tensor | None = None,
    conv_m3: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pad 4-tap causal depthwise conv across sequence axis [B, T, D] with optional pack masks."""
    t = u.shape[1]
    p = F.pad(u, (0, 0, 3, 0))
    wt = w.to(dtype=u.dtype, device=u.device)
    bt = b.to(dtype=u.dtype, device=u.device)
    lag1 = p[:, 2 : 2 + t, :]
    lag2 = p[:, 1 : 1 + t, :]
    lag3 = p[:, 0 : t, :]
    if conv_m1 is not None:
        dt = u.dtype
        lag1 = lag1 * conv_m1.to(dt)
        lag2 = lag2 * conv_m2.to(dt)
        lag3 = lag3 * conv_m3.to(dt)
    return (
        p[:, 3 : 3 + t, :] * wt[0]
        + lag1 * wt[1]
        + lag2 * wt[2]
        + lag3 * wt[3]
        + bt
    )


def _causal_dwconv4_cached(
    u: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    conv_state: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cached 4-tap causal depthwise conv [B, T, D] updating conv_state [B, 3, D] in place."""
    t = u.shape[1]
    if t == 0:
        return u.clone()
    if valid_mask is not None:
        u = u * valid_mask.unsqueeze(-1).to(u.dtype)
    p = torch.cat([conv_state.to(u.dtype), u], dim=1)
    wt = w.to(dtype=u.dtype, device=u.device)
    bt = b.to(dtype=u.dtype, device=u.device)
    out = (
        p[:, 3 : 3 + t, :] * wt[0]
        + p[:, 2 : 2 + t, :] * wt[1]
        + p[:, 1 : 1 + t, :] * wt[2]
        + p[:, 0 : t, :] * wt[3]
        + bt
    )
    conv_state.copy_(p[:, -3:, :].to(conv_state.dtype))
    return out


def build_pack_context(
    doc_id: torch.Tensor,
    pos_id: torch.Tensor,
    *,
    need_attn: bool = True,
    need_swa: bool = True,
    compact_attention: bool = False,
) -> dict[str, PackedAttention | torch.Tensor | None]:
    """Construct zero-leakage boundary masks and per-conversation positions for packed sequences."""
    b, t = doc_id.shape
    d_pad = F.pad(doc_id, (3, 0), value=-2)
    conv_m1 = (doc_id == d_pad[:, 2 : 2 + t]).unsqueeze(-1)
    conv_m2 = (doc_id == d_pad[:, 1 : 1 + t]).unsqueeze(-1)
    conv_m3 = (doc_id == d_pad[:, 0 : t]).unsqueeze(-1)
    field_keep = (pos_id > 0).to(torch.float32)

    attn_mask = None
    if need_attn and compact_attention:
        attn_mask = packed_attention(doc_id)
    elif need_attn:
        tril = torch.tril(torch.ones((t, t), device=doc_id.device, dtype=torch.bool))
        attn_mask = ((doc_id[:, :, None] == doc_id[:, None, :]) & tril.unsqueeze(0)).unsqueeze(1)

    swa_mask = None
    if need_swa:
        rem = t & 31
        pad_right = (32 - rem) & 31
        t_pad = t + pad_right
        n_blk = t_pad >> 5
        doc_pad = F.pad(doc_id, (0, pad_right), value=-1) if pad_right else doc_id
        doc_q = doc_pad.view(b, n_blk, 32, 1)
        doc_k = F.pad(doc_pad, (32, 0), value=-2).unfold(1, 64, 32).unsqueeze(2)
        same_doc = (doc_q == doc_k).unsqueeze(1)
        swa_mask = same_doc & _build_swa32_mask(n_blk, doc_id.device)

    return dict(
        conv_m1=conv_m1,
        conv_m2=conv_m2,
        conv_m3=conv_m3,
        field_keep=field_keep,
        pos_id=pos_id,
        attn_mask=attn_mask,
        swa_mask=swa_mask,
    )


def fused_field_kqvgd(
    x: torch.Tensor,
    k_w: torch.Tensor,
    k_cw: torch.Tensor,
    k_cb: torch.Tensor,
    q_w: torch.Tensor,
    q_cw: torch.Tensor,
    q_cb: torch.Tensor,
    v_w: torch.Tensor,
    v_b: torch.Tensor,
    wg_w: torch.Tensor,
    wg_b: torch.Tensor,
    dg_w: torch.Tensor,
    dg_b: torch.Tensor,
    heads: int,
    cells: int,
    dh: int,
    conv_m1: torch.Tensor | None = None,
    conv_m2: torch.Tensor | None = None,
    conv_m3: torch.Tensor | None = None,
    field_keep: torch.Tensor | None = None,
):
    """Fused K/Q/V/gate/decay projection sharing the residual activation read of x."""
    b, t, _ = x.shape
    k_raw = _causal_dwconv4(F.linear(x, k_w), k_cw, k_cb, conv_m1, conv_m2, conv_m3)
    q_raw = _causal_dwconv4(F.linear(x, q_w), q_cw, q_cb, conv_m1, conv_m2, conv_m3)
    key = F.normalize(
        F.silu(k_raw).float().reshape(b, t, heads, cells).transpose(1, 2),
        dim=-1, eps=1e-6,
    ).contiguous()
    query = F.normalize(
        F.silu(q_raw).float().reshape(b, t, heads, cells).transpose(1, 2),
        dim=-1, eps=1e-6,
    ).contiguous()
    value = F.linear(x, v_w, v_b).reshape(b, t, heads, dh).transpose(1, 2).float().contiguous()
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        w_cat = torch.cat([wg_w.float(), dg_w.float()], dim=0)
        b_cat = torch.cat([wg_b.float(), dg_b.float()], dim=0)
        gates = F.linear(xf, w_cat, b_cat).sigmoid().transpose(1, 2)
        gate = gates[:, :heads].contiguous()
        decay = gates[:, heads:].contiguous()
    if field_keep is not None:
        fk = field_keep[:, None, :]
        query = (query * fk.unsqueeze(-1)).contiguous()
        decay = (decay * fk).contiguous()
    return key, query, value, gate, decay


def fused_field_out(read: torch.Tensor, out_w: torch.Tensor, out_b: torch.Tensor) -> torch.Tensor:
    """Fused transpose + reshape + output projection from FP32 delta field read."""
    b, h, t, dh = read.shape
    return F.linear(read.transpose(1, 2).reshape(b, t, h * dh), out_w, out_b)


def fused_field_out_gated(
    read: torch.Tensor,
    x: torch.Tensor,
    og_w: torch.Tensor,
    og_b: torch.Tensor,
    out_w: torch.Tensor,
    out_b: torch.Tensor,
) -> torch.Tensor:
    """Fused FP32 sigmoid output gate + transpose + reshape + output projection."""
    b, h, t, dh = read.shape
    with torch.autocast(device_type=x.device.type, enabled=False):
        og = torch.sigmoid(
            F.linear(x.float(), og_w.float(), og_b.float())
        ).transpose(1, 2).unsqueeze(-1)
    gated = read * og
    return F.linear(gated.transpose(1, 2).reshape(b, t, h * dh), out_w, out_b)


class GatedDeltaMultiDimField(nn.Module):
    """Multi-dim decoupled K/Q + single-pad conv4 + SiLU + L2 norm + fused FP32 gates."""

    def __init__(self, dim: int, heads: int = 8, cells: int = 32, *,
                 seed: int = 2801, gate_bias: float = -2.0,
                 decay_bias_schedule: tuple[float, ...] | list[float] | None = None,
                 write_gate_bias_schedule: tuple[float, ...] | list[float] | None = None,
                 k_conv_lag_bias: tuple[tuple[float, ...], ...] | list[list[float]] | None = None):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.dim = int(dim)
        self.heads = int(heads)
        self.cells = int(cells)
        self.dh = self.dim // self.heads
        mc = self.heads * self.cells
        if decay_bias_schedule is not None:
            decay_schedule = tuple(float(v) for v in decay_bias_schedule)
            if len(decay_schedule) != self.heads:
                raise ValueError(f'len(decay_bias_schedule)={len(decay_schedule)} != heads={self.heads}')
        else:
            decay_schedule = build_decay_bias_schedule(self.heads)

        gen = torch.Generator(device='cpu').manual_seed(seed)
        self.k_proj = nn.Linear(self.dim, mc, bias=False)
        self.q_proj = nn.Linear(self.dim, mc, bias=False)
        nn.init.normal_(self.k_proj.weight, std=0.02, generator=gen)
        nn.init.normal_(self.q_proj.weight, std=0.02, generator=gen)

        bound = 1.0 / math.sqrt(4.0)
        self.k_conv_w = nn.Parameter(torch.empty(4, mc).uniform_(-bound, bound, generator=gen))
        if k_conv_lag_bias is not None:
            lag_t = torch.tensor(k_conv_lag_bias, dtype=torch.float32)
            if lag_t.shape != (self.heads, 4):
                raise ValueError(f'k_conv_lag_bias shape {tuple(lag_t.shape)} != ({self.heads}, 4)')
            with torch.no_grad():
                # _causal_dwconv4 indexes k_conv_w[lag] with lag=0..3; add per-head lag bias while keeping cell diversity.
                self.k_conv_w.view(4, self.heads, self.cells).add_(lag_t.t().unsqueeze(-1))
        self.k_conv_b = nn.Parameter(torch.zeros(mc))
        self.q_conv_w = nn.Parameter(torch.empty(4, mc).uniform_(-bound, bound, generator=gen))
        self.q_conv_b = nn.Parameter(torch.zeros(mc))

        self.write_gate = nn.Linear(self.dim, self.heads)
        self.value = nn.Linear(self.dim, self.dim)
        self.out = nn.Linear(self.dim, self.dim)
        nn.init.normal_(self.write_gate.weight, std=0.02, generator=gen)
        if write_gate_bias_schedule is not None:
            wg_sched = tuple(float(v) for v in write_gate_bias_schedule)
            if len(wg_sched) != self.heads:
                raise ValueError(f'len(write_gate_bias_schedule)={len(wg_sched)} != heads={self.heads}')
            with torch.no_grad():
                self.write_gate.bias.copy_(torch.tensor(wg_sched, dtype=torch.float32))
        else:
            nn.init.constant_(self.write_gate.bias, float(gate_bias))
        nn.init.normal_(self.value.weight, std=0.02, generator=gen)
        nn.init.zeros_(self.value.bias)
        nn.init.normal_(self.out.weight, std=0.02, generator=gen)
        nn.init.zeros_(self.out.bias)

        self.decay_gate = nn.Linear(self.dim, self.heads)
        decay_gen = torch.Generator(device='cpu').manual_seed(seed + 777)
        with torch.no_grad():
            nn.init.normal_(self.decay_gate.weight, std=0.005, generator=decay_gen)
            self.decay_gate.bias.copy_(torch.tensor(decay_schedule, dtype=torch.float32))

    def compute_kqgd(
        self,
        x: torch.Tensor,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
        field_keep: torch.Tensor | None = None,
    ):
        b, t, _ = x.shape
        k_raw = _causal_dwconv4(self.k_proj(x), self.k_conv_w, self.k_conv_b, conv_m1, conv_m2, conv_m3)
        q_raw = _causal_dwconv4(self.q_proj(x), self.q_conv_w, self.q_conv_b, conv_m1, conv_m2, conv_m3)
        key = F.normalize(
            F.silu(k_raw).float().reshape(b, t, self.heads, self.cells).transpose(1, 2),
            dim=-1, eps=1e-6,
        ).contiguous()
        query = F.normalize(
            F.silu(q_raw).float().reshape(b, t, self.heads, self.cells).transpose(1, 2),
            dim=-1, eps=1e-6,
        ).contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            w_cat = torch.cat([self.write_gate.weight.float(), self.decay_gate.weight.float()], dim=0)
            b_cat = torch.cat([self.write_gate.bias.float(), self.decay_gate.bias.float()], dim=0)
            gates = F.linear(xf, w_cat, b_cat).sigmoid().transpose(1, 2)
            gate = gates[:, : self.heads].contiguous()
            decay = gates[:, self.heads :].contiguous()
        if field_keep is not None:
            fk = field_keep[:, None, :]
            query = (query * fk.unsqueeze(-1)).contiguous()
            decay = (decay * fk).contiguous()
        return key, query, gate, decay

    def forward(
        self,
        x: torch.Tensor,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
        field_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        if t == 0:
            return x.clone()
        kqvgd_fn = getattr(self, '_compiled_kqvgd_fn', None)
        if kqvgd_fn is not None:
            key, query, value, gate, decay = kqvgd_fn(
                x,
                self.k_proj.weight,
                self.k_conv_w,
                self.k_conv_b,
                self.q_proj.weight,
                self.q_conv_w,
                self.q_conv_b,
                self.value.weight,
                self.value.bias,
                self.write_gate.weight,
                self.write_gate.bias,
                self.decay_gate.weight,
                self.decay_gate.bias,
                self.heads,
                self.cells,
                self.dh,
                conv_m1,
                conv_m2,
                conv_m3,
                field_keep,
            )
        else:
            key, query, gate, decay = self.compute_kqgd(x, conv_m1, conv_m2, conv_m3, field_keep)
            value = self.value(x).reshape(b, t, self.heads, self.dh).transpose(1, 2).float().contiguous()
        read = field.gated_delta_notau_read(key, query, value, gate, decay)
        out_fn = getattr(self, '_compiled_read_out_fn', None)
        if out_fn is not None:
            return out_fn(read, self.out.weight, self.out.bias)
        return self.out(read.transpose(1, 2).reshape(b, t, d))

    def _compute_cached_kqvgd(
        self,
        x: torch.Tensor,
        layer_cache,
        valid_mask: torch.Tensor | None,
        *,
        apply_silu: bool,
        erase_mode: str = 'standard',
        field_keep: torch.Tensor | None = None,
    ):
        b, t, _ = x.shape
        k_raw = _causal_dwconv4_cached(
            self.k_proj(x), self.k_conv_w, self.k_conv_b, layer_cache.k_conv_state, valid_mask=valid_mask,
        )
        q_raw = _causal_dwconv4_cached(
            self.q_proj(x), self.q_conv_w, self.q_conv_b, layer_cache.q_conv_state, valid_mask=valid_mask,
        )
        if apply_silu:
            k_raw = F.silu(k_raw)
            q_raw = F.silu(q_raw)
        key = F.normalize(
            k_raw.float().reshape(b, t, self.heads, self.cells).transpose(1, 2),
            dim=-1, eps=1e-6,
        ).contiguous()
        query = F.normalize(
            q_raw.float().reshape(b, t, self.heads, self.cells).transpose(1, 2),
            dim=-1, eps=1e-6,
        ).contiguous()
        value = self.value(x).reshape(b, t, self.heads, self.dh).transpose(1, 2).float().contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            w_cat = torch.cat([self.write_gate.weight.float(), self.decay_gate.weight.float()], dim=0)
            b_cat = torch.cat([self.write_gate.bias.float(), self.decay_gate.bias.float()], dim=0)
            logits = F.linear(xf, w_cat, b_cat).transpose(1, 2)
            gate_logit = logits[:, : self.heads]
            if erase_mode == 'gdn2_a2':
                b_gate = gate_logit.sigmoid()
                gate = (gate_logit + math.log(2.0)).sigmoid().contiguous()
                value = (value * (0.5 * (1.0 + b_gate)).unsqueeze(-1)).contiguous()
            elif erase_mode == 'householder_gs2':
                gate = (2.0 * gate_logit.sigmoid()).contiguous()
                value = (value * 0.5).contiguous()
            else:
                gate = gate_logit.sigmoid().contiguous()
            decay = logits[:, self.heads :].sigmoid().contiguous()
        if field_keep is not None:
            fk = field_keep[:, None, :]
            query = (query * fk.unsqueeze(-1)).contiguous()
            decay = (decay * fk).contiguous()
        if valid_mask is not None:
            vm = valid_mask[:, None, :]
            gate = torch.where(vm, gate, 0.0)
            decay = torch.where(vm, decay, 1.0)
        return key, query, value, gate, decay

    def _run_cached_field(
        self,
        x: torch.Tensor,
        layer_cache,
        valid_mask: torch.Tensor | None = None,
        *,
        apply_silu: bool,
        erase_mode: str = 'standard',
        field_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        if t == 0:
            return x.clone()
        key, query, value, gate, decay = self._compute_cached_kqvgd(
            x, layer_cache, valid_mask, apply_silu=apply_silu, erase_mode=erase_mode, field_keep=field_keep,
        )
        if t == 1:
            read_step, new_state = field.gated_delta_notau_step(
                key[:, :, 0], query[:, :, 0], value[:, :, 0],
                gate[:, :, 0], decay[:, :, 0], layer_cache.field_state,
            )
            layer_cache.field_state.copy_(new_state)
            read = read_step.unsqueeze(2)
        else:
            read, new_state = field.gated_delta_notau_stateful(
                key, query, value, gate, decay, initial_state=layer_cache.field_state,
            )
            layer_cache.field_state.copy_(new_state)
        o_gate = getattr(self, 'o_gate', None)
        if o_gate is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                og = torch.sigmoid(
                    F.linear(x.float(), o_gate.weight.float(), o_gate.bias.float())
                ).transpose(1, 2).unsqueeze(-1)
            read = (read * og).contiguous()
        return self.out(read.transpose(1, 2).reshape(b, t, d))

    def forward_cached(
        self,
        x: torch.Tensor,
        layer_cache,
        valid_mask: torch.Tensor | None = None,
        field_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._run_cached_field(x, layer_cache, valid_mask, apply_silu=True, field_keep=field_keep)


def fused_linear_sphere_kqvgd_logits_cat(
    x: torch.Tensor,
    k_w: torch.Tensor,
    k_cw: torch.Tensor,
    k_cb: torch.Tensor,
    q_w: torch.Tensor,
    q_cw: torch.Tensor,
    q_cb: torch.Tensor,
    v_w: torch.Tensor,
    v_b: torch.Tensor,
    wg_w: torch.Tensor,
    wg_b: torch.Tensor,
    dg_w: torch.Tensor,
    dg_b: torch.Tensor,
    heads: int,
    cells: int,
    dh: int,
    conv_m1: torch.Tensor | None = None,
    conv_m2: torch.Tensor | None = None,
    conv_m3: torch.Tensor | None = None,
    field_keep: torch.Tensor | None = None,
):
    """Fused LinearSphere projection with concatenated K+Q+V GEMM + FP32 gate_logit/decay."""
    b, t, _ = x.shape
    mc = heads * cells
    d = heads * dh
    w_kqv = torch.cat([k_w, q_w, v_w], dim=0)
    kqv = F.linear(x, w_kqv)
    k_lin, q_lin, v_lin = torch.split(kqv, [mc, mc, d], dim=-1)
    k_raw = _causal_dwconv4(k_lin, k_cw, k_cb, conv_m1, conv_m2, conv_m3)
    q_raw = _causal_dwconv4(q_lin, q_cw, q_cb, conv_m1, conv_m2, conv_m3)
    key = F.normalize(
        k_raw.float().reshape(b, t, heads, cells).transpose(1, 2),
        dim=-1, eps=1e-6,
    ).contiguous()
    query = F.normalize(
        q_raw.float().reshape(b, t, heads, cells).transpose(1, 2),
        dim=-1, eps=1e-6,
    ).contiguous()
    v_lin = v_lin + v_b.to(v_lin.dtype)
    value = v_lin.reshape(b, t, heads, dh).transpose(1, 2).float().contiguous()
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        w_cat = torch.cat([wg_w.float(), dg_w.float()], dim=0)
        b_cat = torch.cat([wg_b.float(), dg_b.float()], dim=0)
        logits = F.linear(xf, w_cat, b_cat).transpose(1, 2)
        gate_logit = logits[:, :heads].contiguous()
        decay = logits[:, heads:].sigmoid().contiguous()
    if field_keep is not None:
        fk = field_keep[:, None, :]
        query = (query * fk.unsqueeze(-1)).contiguous()
        decay = (decay * fk).contiguous()
    return key, query, value, gate_logit, decay


def apply_erase_to_prob_gate_value(
    gate: torch.Tensor,
    value: torch.Tensor,
    erase_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform probability write gate and value for gdn2_a2 or householder_gs2 erase modes."""
    if erase_mode == 'gdn2_a2':
        value = (value * (0.5 * (1.0 + gate)).unsqueeze(-1)).contiguous()
        gate = (2.0 * gate / (1.0 + gate)).contiguous()
        return gate, value
    if erase_mode == 'householder_gs2':
        return (2.0 * gate).contiguous(), (value * 0.5).contiguous()
    return gate, value


class LinearSphereGatedDeltaField(GatedDeltaMultiDimField):
    """GatedDeltaMultiDimField with full-sphere linear keys/queries and E1-fix ReWY Triton kernel."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        cells: int = 32,
        *,
        seed: int = 2801,
        gate_bias: float = -2.0,
        decay_bias_schedule=None,
        write_gate_bias_schedule=None,
        k_conv_lag_bias=None,
        use_e1_fix: bool = True,
        erase_mode: str = 'standard',
        recompute_mode: str = 'none',
        output_gate: bool = False,
        output_gate_bias: float = 1.5,
    ):
        if erase_mode not in ('standard', 'gdn2_a2', 'householder_gs2'):
            raise ValueError(f'unsupported erase_mode {erase_mode!r}')
        if recompute_mode not in ('none', 'wu', 'all'):
            raise ValueError(f'unsupported recompute_mode {recompute_mode!r}')
        super().__init__(
            dim,
            heads=heads,
            cells=cells,
            seed=seed,
            gate_bias=gate_bias,
            decay_bias_schedule=decay_bias_schedule,
            write_gate_bias_schedule=write_gate_bias_schedule,
            k_conv_lag_bias=k_conv_lag_bias,
        )
        self.use_e1_fix = bool(use_e1_fix)
        self.erase_mode = str(erase_mode)
        self.recompute_mode = str(recompute_mode)
        self.output_gate = bool(output_gate)
        self.output_gate_bias = float(output_gate_bias)
        if self.output_gate:
            self.o_gate = nn.Linear(self.dim, self.heads, bias=True)
            nn.init.normal_(self.o_gate.weight, std=0.02)
            nn.init.constant_(self.o_gate.bias, self.output_gate_bias)
        else:
            self.o_gate = None

    def _apply_erase_to_gate_value(self, gate_logit: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        if self.erase_mode == 'gdn2_a2':
            b_gate = torch.sigmoid(gate_logit)
            value = (value * (0.5 * (1.0 + b_gate)).unsqueeze(-1)).contiguous()
            gate_logit = (gate_logit + math.log(2.0)).contiguous()
            return gate_logit, value, 1.0
        if self.erase_mode == 'householder_gs2':
            return gate_logit, (value * 0.5).contiguous(), 2.0
        return gate_logit, value, 1.0

    def compute_kqgd(
        self,
        x: torch.Tensor,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
        field_keep: torch.Tensor | None = None,
    ):
        b, t, _ = x.shape
        k_raw = _causal_dwconv4(self.k_proj(x), self.k_conv_w, self.k_conv_b, conv_m1, conv_m2, conv_m3)
        q_raw = _causal_dwconv4(self.q_proj(x), self.q_conv_w, self.q_conv_b, conv_m1, conv_m2, conv_m3)
        key = F.normalize(
            k_raw.float().reshape(b, t, self.heads, self.cells).transpose(1, 2),
            dim=-1, eps=1e-6,
        ).contiguous()
        query = F.normalize(
            q_raw.float().reshape(b, t, self.heads, self.cells).transpose(1, 2),
            dim=-1, eps=1e-6,
        ).contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            w_cat = torch.cat([self.write_gate.weight.float(), self.decay_gate.weight.float()], dim=0)
            b_cat = torch.cat([self.write_gate.bias.float(), self.decay_gate.bias.float()], dim=0)
            gates = F.linear(xf, w_cat, b_cat).sigmoid().transpose(1, 2)
            gate = gates[:, : self.heads].contiguous()
            decay = gates[:, self.heads :].contiguous()
        if field_keep is not None:
            fk = field_keep[:, None, :]
            query = (query * fk.unsqueeze(-1)).contiguous()
            decay = (decay * fk).contiguous()
        return key, query, gate, decay

    def forward(
        self,
        x: torch.Tensor,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
        field_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        if t == 0:
            return x.clone()
        kqvgd_fn = getattr(self, '_compiled_kqvgd_fn', None)
        if self.use_e1_fix and x.device.type == 'cuda':
            if kqvgd_fn is not None:
                key, query, value, gate_logit, decay = kqvgd_fn(
                    x,
                    self.k_proj.weight,
                    self.k_conv_w,
                    self.k_conv_b,
                    self.q_proj.weight,
                    self.q_conv_w,
                    self.q_conv_b,
                    self.value.weight,
                    self.value.bias,
                    self.write_gate.weight,
                    self.write_gate.bias,
                    self.decay_gate.weight,
                    self.decay_gate.bias,
                    self.heads,
                    self.cells,
                    self.dh,
                    conv_m1,
                    conv_m2,
                    conv_m3,
                    field_keep,
                )
            else:
                k_raw = _causal_dwconv4(self.k_proj(x), self.k_conv_w, self.k_conv_b, conv_m1, conv_m2, conv_m3)
                q_raw = _causal_dwconv4(self.q_proj(x), self.q_conv_w, self.q_conv_b, conv_m1, conv_m2, conv_m3)
                key = F.normalize(
                    k_raw.float().reshape(b, t, self.heads, self.cells).transpose(1, 2),
                    dim=-1, eps=1e-6,
                ).contiguous()
                query = F.normalize(
                    q_raw.float().reshape(b, t, self.heads, self.cells).transpose(1, 2),
                    dim=-1, eps=1e-6,
                ).contiguous()
                value = self.value(x).reshape(b, t, self.heads, self.dh).transpose(1, 2).float().contiguous()
                with torch.autocast(device_type=x.device.type, enabled=False):
                    xf = x.float()
                    w_cat = torch.cat([self.write_gate.weight.float(), self.decay_gate.weight.float()], dim=0)
                    b_cat = torch.cat([self.write_gate.bias.float(), self.decay_gate.bias.float()], dim=0)
                    logits = F.linear(xf, w_cat, b_cat).transpose(1, 2)
                    gate_logit = logits[:, : self.heads].contiguous()
                    decay = logits[:, self.heads :].sigmoid().contiguous()
                if field_keep is not None:
                    fk = field_keep[:, None, :]
                    query = (query * fk.unsqueeze(-1)).contiguous()
                    decay = (decay * fk).contiguous()
            gate_logit, value, gate_scale = self._apply_erase_to_gate_value(gate_logit, value)
            read = field.gated_delta_notau_logit_read(
                key, query, value, gate_logit, decay,
                gate_scale=gate_scale, recompute_mode=self.recompute_mode,
            )
        else:
            key, query, gate, decay = self.compute_kqgd(x, conv_m1, conv_m2, conv_m3, field_keep)
            value = self.value(x).reshape(b, t, self.heads, self.dh).transpose(1, 2).float().contiguous()
            gate, value = apply_erase_to_prob_gate_value(gate, value, self.erase_mode)
            read = field.gated_delta_notau_read(key, query, value, gate, decay)
        if self.o_gate is not None:
            gated_out_fn = getattr(self, '_compiled_read_out_gated_fn', None)
            if gated_out_fn is not None:
                return gated_out_fn(
                    read, x, self.o_gate.weight, self.o_gate.bias, self.out.weight, self.out.bias
                )
            with torch.autocast(device_type=x.device.type, enabled=False):
                og = torch.sigmoid(
                    F.linear(x.float(), self.o_gate.weight.float(), self.o_gate.bias.float())
                ).transpose(1, 2).unsqueeze(-1)
            read = (read * og).contiguous()
        out_fn = getattr(self, '_compiled_read_out_fn', None)
        if out_fn is not None:
            return out_fn(read, self.out.weight, self.out.bias)
        return self.out(read.transpose(1, 2).reshape(b, t, d))

    def forward_cached(
        self,
        x: torch.Tensor,
        layer_cache,
        valid_mask: torch.Tensor | None = None,
        field_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._run_cached_field(
            x, layer_cache, valid_mask, apply_silu=False, erase_mode=self.erase_mode, field_keep=field_keep,
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _build_rope_tables(
    dim: int,
    length: int,
    base: float,
    device: torch.device | str,
    rot_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    if rot_dim is not None:
        inv_freq = inv_freq[: rot_dim // 2]
    pos = torch.arange(length, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def _build_swa32_mask(n_blocks: int, device: torch.device | str) -> torch.Tensor:
    i_idx = torch.arange(32, device=device)[:, None]
    j_idx = torch.arange(64, device=device)[None, :]
    mid_mask = (j_idx > i_idx) & (j_idx <= 32 + i_idx)
    first_mask = mid_mask & (j_idx >= 32)
    if n_blocks <= 1:
        return first_mask[None, None, None, :, :]
    mask = torch.cat(
        [first_mask.unsqueeze(0), mid_mask.unsqueeze(0).expand(n_blocks - 1, -1, -1)],
        dim=0,
    )
    return mask[None, None, :, :, :]


class RotaryEmbedding(nn.Module):
    """1D Rotary Position Embedding (supports optional partial-RoPE rot_dim <= dim)."""

    def __init__(self, dim: int, max_len: int = 2048, base: float = 10000.0, rot_dim: int | None = None):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f'RoPE head_dim must be even, got {dim}')
        self.dim = int(dim)
        self.rot_dim = self.dim if rot_dim is None else int(rot_dim)
        if self.rot_dim < 0 or self.rot_dim > self.dim or self.rot_dim % 2 != 0:
            raise ValueError(f'rot_dim must be even in [0, {self.dim}], got {self.rot_dim}')
        self.max_len = int(max_len)
        self.base = float(base)
        cos, sin = _build_rope_tables(self.dim, self.max_len, self.base, 'cpu', rot_dim=self.rot_dim)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)

    def _ensure_len(self, t: int, device: torch.device):
        if t <= self.cos.shape[2]:
            return self.cos, self.sin
        new_len = max(t, self.cos.shape[2] * 2)
        cos, sin = _build_rope_tables(self.dim, new_len, self.base, device, rot_dim=self.rot_dim)
        self.cos = cos
        self.sin = sin
        return cos, sin

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos_id: torch.Tensor | None = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rot_dim == 0:
            return q, k
        t = q.shape[2]
        if (
            pos_id is None
            or torch.compiler.is_compiling()
            or (q.device.type == 'cuda' and torch.cuda.is_current_stream_capturing())
        ):
            cos, sin = self._ensure_len(int(offset) + t, q.device)
        else:
            req_len = max(int(offset) + t, int(pos_id.max().item()) + 1)
            cos, sin = self._ensure_len(req_len, q.device)
        if pos_id is None:
            c = cos[:, :, offset : offset + t, :].to(dtype=q.dtype)
            s = sin[:, :, offset : offset + t, :].to(dtype=q.dtype)
        else:
            c = F.embedding(pos_id, cos[0, 0]).unsqueeze(1).to(dtype=q.dtype)
            s = F.embedding(pos_id, sin[0, 0]).unsqueeze(1).to(dtype=q.dtype)
        if self.rot_dim == self.dim:
            return q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s
        r = self.rot_dim
        q_rot, q_pass = q[..., :r], q[..., r:]
        k_rot, k_pass = k[..., :r], k[..., r:]
        q_rot = q_rot * c + _rotate_half(q_rot) * s
        k_rot = k_rot * c + _rotate_half(k_rot) * s
        return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)


class PerHeadRMSNorm(nn.Module):
    """Per-head RMSNorm over [B, H, T, dh] with independent [H, dh] weights."""

    def __init__(self, heads: int, dh: int, eps: float = 1e-6):
        super().__init__()
        self.heads = int(heads)
        self.dh = int(dh)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.heads, self.dh))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.rms_norm(x, (self.dh,), None, self.eps)
        return normed * self.weight.to(x.dtype).view(1, self.heads, 1, self.dh)


class RotarySlidingWindowAttention(nn.Module):
    """Strictly causal O(T * W) RoPE sliding-window attention using Block-32 Tensor Core layout."""

    def __init__(
        self,
        dim: int,
        heads: int,
        window: int = 32,
        max_len: int = 2048,
        *,
        rope_base: float = 10000.0,
        qk_rmsnorm: bool = False,
        qk_rmsnorm_per_head: bool = False,
    ):
        super().__init__()
        if window != 32:
            raise ValueError(f'Block-32 RotarySlidingWindowAttention requires window=32, got {window}')
        if max_len % 32 != 0:
            raise ValueError(f'max_len must be divisible by 32, got {max_len}')
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.dim = int(dim)
        self.heads = int(heads)
        self.dh = self.dim // self.heads
        self.window = int(window)
        self.max_len = int(max_len)
        self.rope_base = float(rope_base)
        self.qk_rmsnorm = bool(qk_rmsnorm)
        self.qk_rmsnorm_per_head = bool(qk_rmsnorm_per_head)
        self.qkv = nn.Linear(self.dim, 3 * self.dim)
        self.out = nn.Linear(self.dim, self.dim)
        if self.qk_rmsnorm:
            norm_cls = (lambda: PerHeadRMSNorm(self.heads, self.dh)) if self.qk_rmsnorm_per_head else (lambda: nn.RMSNorm(self.dh))
            self.q_norm = norm_cls()
            self.k_norm = norm_cls()
        self.rope = RotaryEmbedding(self.dh, max_len=self.max_len, base=self.rope_base)
        self.register_buffer('block_valid_mask', _build_swa32_mask(self.max_len // 32, 'cpu'), persistent=False)

    def _ensure_mask_blocks(self, n_blk: int, device: torch.device) -> torch.Tensor:
        if n_blk <= self.block_valid_mask.shape[2]:
            return self.block_valid_mask
        mask = _build_swa32_mask(n_blk, device)
        self.block_valid_mask = mask
        return mask

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor | None = None,
        swa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        if t == 0:
            return x.clone()
        q, k, v = (
            self.qkv(x)
            .view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if self.qk_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, pos_id=pos_id)

        rem = t & 31
        pad_right = (32 - rem) & 31
        t_pad = t + pad_right
        n_blk = t_pad >> 5

        if pad_right:
            q = F.pad(q, (0, 0, 0, pad_right))
            k = F.pad(k, (0, 0, 32, pad_right))
            v = F.pad(v, (0, 0, 32, pad_right))
        else:
            k = F.pad(k, (0, 0, 32, 0))
            v = F.pad(v, (0, 0, 32, 0))

        q_blk = q.view(b, self.heads, n_blk, 32, self.dh)
        k_win = k.unfold(2, 64, 32)
        v_win = v.unfold(2, 64, 32).transpose(-1, -2)
        scores = torch.matmul(q_blk, k_win) * (self.dh ** -0.5)
        if swa_mask is not None:
            scores = scores.masked_fill(~swa_mask, float('-inf'))
        else:
            mask = self._ensure_mask_blocks(n_blk, x.device)
            scores = scores.masked_fill(~mask[:, :, :n_blk, :, :], float('-inf'))
        probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
        y_blk = torch.matmul(probs, v_win)

        y = y_blk.reshape(b, self.heads, t_pad, self.dh)[:, :, :t, :]
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))

    def _run_swa_cached(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        b: int,
        t: int,
        c: int,
        layer_cache,
        *,
        start_pos: int,
        pos_id: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.qk_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, pos_id=pos_id, offset=start_pos)
        win_len = self.window - 1
        cur_valid = (
            valid_mask
            if valid_mask is not None
            else torch.ones((b, t), device=q.device, dtype=torch.bool)
        )
        k_cat = torch.cat([layer_cache.k_win.to(k.dtype), k], dim=2)
        v_cat = torch.cat([layer_cache.v_win.to(v.dtype), v], dim=2)
        valid_cat = torch.cat([layer_cache.win_valid, cur_valid], dim=1)

        if t == 1:
            scores = torch.matmul(q, k_cat.transpose(-1, -2)) * (self.dh ** -0.5)
            mask = valid_cat.clone()
            if valid_mask is not None:
                mask[:, -1] |= ~cur_valid[:, 0]
            scores = scores.masked_fill(~mask[:, None, None, :], float('-inf'))
            probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
            y = torch.matmul(probs, v_cat)
        else:
            rem = t & 31
            pad_right = (32 - rem) & 31
            t_pad = t + pad_right
            n_blk = t_pad >> 5
            k_buf = F.pad(k_cat, (0, 0, 1, pad_right))
            v_buf = F.pad(v_cat, (0, 0, 1, pad_right))
            q_pad = F.pad(q, (0, 0, 0, pad_right)) if pad_right else q
            valid_buf = F.pad(valid_cat, (1, pad_right), value=False)

            q_blk = q_pad.view(b, self.heads, n_blk, 32, self.dh)
            k_win = k_buf.unfold(2, 64, 32)
            v_win = v_buf.unfold(2, 64, 32).transpose(-1, -2)
            scores = torch.matmul(q_blk, k_win) * (self.dh ** -0.5)

            i_idx = torch.arange(32, device=q.device)[:, None]
            j_idx = torch.arange(64, device=q.device)[None, :]
            mid_mask = (j_idx > i_idx) & (j_idx <= 32 + i_idx)
            k_valid_blk = valid_buf.unfold(1, 64, 32)[:, None, :, None, :]
            mask = mid_mask[None, None, None, :, :] & k_valid_blk
            diag = (j_idx == 32 + i_idx)[None, None, None, :, :]
            mask = mask | (~mask.any(dim=-1, keepdim=True) & diag)

            scores = scores.masked_fill(~mask, float('-inf'))
            probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
            y_blk = torch.matmul(probs, v_win)
            y = y_blk.reshape(b, self.heads, t_pad, self.dh)[:, :, :t, :]

        layer_cache.k_win.copy_(k_cat[:, :, -win_len:].to(layer_cache.k_win.dtype))
        layer_cache.v_win.copy_(v_cat[:, :, -win_len:].to(layer_cache.v_win.dtype))
        layer_cache.win_valid.copy_(valid_cat[:, -win_len:])
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))

    def forward_cached(
        self,
        x: torch.Tensor,
        layer_cache,
        *,
        start_pos: int,
        pos_id: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        if t == 0:
            return x.clone()
        qkv = self.qkv(x)
        if getattr(self, 'use_qkv_conv', False):
            qkv = _causal_dwconv4_cached(
                qkv, self.qkv_conv_w, self.qkv_conv_b, layer_cache.qkv_conv_state, valid_mask=valid_mask,
            )
        q, k, v = (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        return self._run_swa_cached(
            q, k, v, b, t, c, layer_cache,
            start_pos=start_pos, pos_id=pos_id, valid_mask=valid_mask,
        )


def _init_qkv_conv_params(dim: int) -> tuple[nn.Parameter, nn.Parameter]:
    """Create lag-0 identity-initialized 4-tap causal depthwise conv parameters for fused QKV."""
    w = torch.zeros(4, 3 * dim, dtype=torch.float32)
    w[0].fill_(1.0)
    b = torch.zeros(3 * dim, dtype=torch.float32)
    return nn.Parameter(w), nn.Parameter(b)


class CanonSWA(RotarySlidingWindowAttention):
    """RotarySlidingWindowAttention with optional 4-tap causal depthwise conv on fused QKV (Canon-B)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        window: int = 32,
        max_len: int = 2048,
        *,
        rope_base: float = 10000.0,
        qkv_conv: bool = False,
        qk_rmsnorm: bool = False,
        qk_rmsnorm_per_head: bool = False,
    ):
        super().__init__(
            dim, heads, window=window, max_len=max_len, rope_base=rope_base,
            qk_rmsnorm=qk_rmsnorm, qk_rmsnorm_per_head=qk_rmsnorm_per_head,
        )
        self.use_qkv_conv = bool(qkv_conv)
        if self.use_qkv_conv:
            self.qkv_conv_w, self.qkv_conv_b = _init_qkv_conv_params(self.dim)
        else:
            self.qkv_conv_w = None
            self.qkv_conv_b = None

    def _compute_qkv(
        self,
        x: torch.Tensor,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        qkv = self.qkv(x)
        if self.use_qkv_conv:
            qkv = _causal_dwconv4(qkv, self.qkv_conv_w, self.qkv_conv_b, conv_m1, conv_m2, conv_m3)
        return (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )

    def _run_swa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        b: int,
        t: int,
        c: int,
        pos_id: torch.Tensor | None,
        swa_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.qk_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, pos_id=pos_id)

        rem = t & 31
        pad_right = (32 - rem) & 31
        t_pad = t + pad_right
        n_blk = t_pad >> 5

        if pad_right:
            q = F.pad(q, (0, 0, 0, pad_right))
            k = F.pad(k, (0, 0, 32, pad_right))
            v = F.pad(v, (0, 0, 32, pad_right))
        else:
            k = F.pad(k, (0, 0, 32, 0))
            v = F.pad(v, (0, 0, 32, 0))

        q_blk = q.view(b, self.heads, n_blk, 32, self.dh)
        k_win = k.unfold(2, 64, 32)
        v_win = v.unfold(2, 64, 32).transpose(-1, -2)
        scores = torch.matmul(q_blk, k_win) * (self.dh ** -0.5)
        if swa_mask is not None:
            scores = scores.masked_fill(~swa_mask, float('-inf'))
        else:
            mask = self._ensure_mask_blocks(n_blk, q.device)
            scores = scores.masked_fill(~mask[:, :, :n_blk, :, :], float('-inf'))
        probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
        y_blk = torch.matmul(probs, v_win)

        y = y_blk.reshape(b, self.heads, t_pad, self.dh)[:, :, :t, :]
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor | None = None,
        swa_mask: torch.Tensor | None = None,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        if t == 0:
            return x.clone()
        q, k, v = self._compute_qkv(x, conv_m1=conv_m1, conv_m2=conv_m2, conv_m3=conv_m3)
        return self._run_swa(q, k, v, b, t, c, pos_id, swa_mask)


class V1CaptureSWA(CanonSWA):
    """CanonSWA that also returns its unpadded pre-attention V1 [B, H, T, dh]."""

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor | None = None,
        swa_mask: torch.Tensor | None = None,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        if t == 0:
            return x.clone(), x.new_empty((b, self.heads, 0, self.dh))
        q, k, v = self._compute_qkv(x, conv_m1=conv_m1, conv_m2=conv_m2, conv_m3=conv_m3)
        v1 = v
        return self._run_swa(q, k, v, b, t, c, pos_id, swa_mask), v1

    def forward_cached(
        self,
        x: torch.Tensor,
        layer_cache,
        *,
        start_pos: int,
        pos_id: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        if t == 0:
            return x.clone(), x.new_empty((b, self.heads, 0, self.dh))
        qkv = self.qkv(x)
        if self.use_qkv_conv:
            qkv = _causal_dwconv4_cached(
                qkv, self.qkv_conv_w, self.qkv_conv_b, layer_cache.qkv_conv_state, valid_mask=valid_mask,
            )
        q, k, v = (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        v1 = v
        out = self._run_swa_cached(
            q, k, v, b, t, c, layer_cache,
            start_pos=start_pos, pos_id=pos_id, valid_mask=valid_mask,
        )
        return out, v1


class RotaryFullAttention(nn.Module):
    """Strictly causal RoPE full multi-head attention via PyTorch SDPA with dynamic >2048 extension."""

    def __init__(
        self,
        dim: int,
        heads: int,
        max_len: int = 2048,
        *,
        rope_base: float = 10000.0,
        rope_frac: float = 1.0,
        qk_rmsnorm: bool = False,
        qk_rmsnorm_per_head: bool = False,
        qkv_conv: bool = False,
    ):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.dim = int(dim)
        self.heads = int(heads)
        self.dh = self.dim // self.heads
        self.max_len = int(max_len)
        self.rope_base = float(rope_base)
        self.rope_frac = float(rope_frac)
        if not 0.0 <= self.rope_frac <= 1.0:
            raise ValueError(f'rope_frac must be in [0, 1], got {self.rope_frac}')
        rot_dim = int(round(self.dh * self.rope_frac))
        if rot_dim % 2 != 0:
            raise ValueError(f'partial RoPE dim dh*rope_frac={rot_dim} must be even (dh={self.dh})')
        self.rot_dim = rot_dim
        self.qk_rmsnorm = bool(qk_rmsnorm)
        self.qk_rmsnorm_per_head = bool(qk_rmsnorm_per_head)
        self.use_qkv_conv = bool(qkv_conv)
        self.qkv = nn.Linear(self.dim, 3 * self.dim)
        self.out = nn.Linear(self.dim, self.dim)
        if self.use_qkv_conv:
            self.qkv_conv_w, self.qkv_conv_b = _init_qkv_conv_params(self.dim)
        else:
            self.qkv_conv_w = None
            self.qkv_conv_b = None
        if self.qk_rmsnorm:
            norm_cls = (lambda: PerHeadRMSNorm(self.heads, self.dh)) if self.qk_rmsnorm_per_head else (lambda: nn.RMSNorm(self.dh))
            self.q_norm = norm_cls()
            self.k_norm = norm_cls()
        self.rope = RotaryEmbedding(self.dh, max_len=self.max_len, base=self.rope_base, rot_dim=self.rot_dim)

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor | None = None,
        attn_mask: torch.Tensor | PackedAttention | None = None,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        if t == 0:
            return x.clone()
        qkv = self.qkv(x)
        if self.use_qkv_conv:
            qkv = _causal_dwconv4(qkv, self.qkv_conv_w, self.qkv_conv_b, conv_m1, conv_m2, conv_m3)
        q, k, v = (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if self.qk_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, pos_id=pos_id)
        if isinstance(attn_mask, PackedAttention):
            y = segmented_attention(q, k, v, attn_mask)
        elif attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))

    def _run_attn_cached(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        b: int,
        t: int,
        c: int,
        layer_cache,
        *,
        start_pos: int,
        pos_id: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.qk_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, pos_id=pos_id, offset=start_pos)
        end_pos = start_pos + t
        layer_cache.ensure_capacity(end_pos)
        layer_cache.k_cache[:, :, start_pos:end_pos, :] = k.to(layer_cache.k_cache.dtype)
        layer_cache.v_cache[:, :, start_pos:end_pos, :] = v.to(layer_cache.v_cache.dtype)
        k_all = layer_cache.k_cache[:, :, :end_pos, :].to(q.dtype)
        v_all = layer_cache.v_cache[:, :, :end_pos, :].to(q.dtype)

        if t == 1 and key_valid_mask is None:
            y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        elif t == 1 and key_valid_mask is not None:
            mask = key_valid_mask[:, None, None, :end_pos]
            if valid_mask is not None and not bool(valid_mask.all()):
                mask = mask.clone()
                mask[:, :, :, end_pos - 1] |= ~valid_mask[:, None, :]
            y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, is_causal=False)
        elif start_pos == 0 and key_valid_mask is None:
            y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        else:
            y = bounded_attention(q, k_all, v_all, valid=key_valid_mask)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))

    def forward_cached(
        self,
        x: torch.Tensor,
        layer_cache,
        *,
        start_pos: int,
        pos_id: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        if t == 0:
            return x.clone()
        qkv = self.qkv(x)
        if self.use_qkv_conv:
            qkv = _causal_dwconv4_cached(
                qkv, self.qkv_conv_w, self.qkv_conv_b, layer_cache.qkv_conv_state, valid_mask=valid_mask,
            )
        q, k, v = (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        return self._run_attn_cached(
            q, k, v, b, t, c, layer_cache,
            start_pos=start_pos, pos_id=pos_id, valid_mask=valid_mask, key_valid_mask=key_valid_mask,
        )


class V1CaptureFullAttention(RotaryFullAttention):
    """RotaryFullAttention that also returns its unpadded post-Canon-B V1 [B, H, T, dh]."""

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor | None = None,
        attn_mask: torch.Tensor | PackedAttention | None = None,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        if t == 0:
            return x.clone(), x.new_empty((b, self.heads, 0, self.dh))
        qkv = self.qkv(x)
        if self.use_qkv_conv:
            qkv = _causal_dwconv4(qkv, self.qkv_conv_w, self.qkv_conv_b, conv_m1, conv_m2, conv_m3)
        q, k, v = (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        v1 = v
        if self.qk_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, pos_id=pos_id)
        if isinstance(attn_mask, PackedAttention):
            y = segmented_attention(q, k, v, attn_mask)
        elif attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c)), v1

    def forward_cached(
        self,
        x: torch.Tensor,
        layer_cache,
        *,
        start_pos: int,
        pos_id: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        if t == 0:
            return x.clone(), x.new_empty((b, self.heads, 0, self.dh))
        qkv = self.qkv(x)
        if self.use_qkv_conv:
            qkv = _causal_dwconv4_cached(
                qkv, self.qkv_conv_w, self.qkv_conv_b, layer_cache.qkv_conv_state, valid_mask=valid_mask,
            )
        q, k, v = (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        v1 = v
        out = self._run_attn_cached(
            q, k, v, b, t, c, layer_cache,
            start_pos=start_pos, pos_id=pos_id, valid_mask=valid_mask, key_valid_mask=key_valid_mask,
        )
        return out, v1


class V1InjectFullAttention(RotaryFullAttention):
    """RotaryFullAttention with optional 4-tap causal QKV conv (Canon-B) and V1 residual injection."""

    def __init__(
        self,
        dim: int,
        heads: int,
        max_len: int = 2048,
        *,
        rope_base: float = 10000.0,
        rope_frac: float = 1.0,
        qk_rmsnorm: bool = False,
        qk_rmsnorm_per_head: bool = False,
        v1_gate_bias: float = 0.1,
        v1_resid_mode: str = 'relu',
        qkv_conv: bool = False,
    ):
        if v1_resid_mode not in ('relu', 'convex_gate', 'convex_fixed', 'sigmoid_convex'):
            raise ValueError(f'unsupported v1_resid_mode {v1_resid_mode!r}')
        super().__init__(
            dim,
            heads,
            max_len=max_len,
            rope_base=rope_base,
            rope_frac=rope_frac,
            qk_rmsnorm=qk_rmsnorm,
            qk_rmsnorm_per_head=qk_rmsnorm_per_head,
            qkv_conv=qkv_conv,
        )
        self.v1_resid_mode = str(v1_resid_mode)
        self.v1_gate_bias_init = float(v1_gate_bias)
        if self.v1_resid_mode == 'convex_fixed':
            self.v1_gate = None
        else:
            self.v1_gate = nn.Linear(self.dim, self.heads, bias=True)
            nn.init.normal_(self.v1_gate.weight, std=0.02)
            nn.init.constant_(self.v1_gate.bias, self.v1_gate_bias_init)

    def _inject_v1(self, x: torch.Tensor, v: torch.Tensor, v1: torch.Tensor | None) -> torch.Tensor:
        if v1 is None:
            return v
        if self.v1_resid_mode == 'convex_fixed':
            return v + 0.25 * (v1 - v)
        if self.v1_resid_mode == 'sigmoid_convex':
            w = torch.sigmoid(self.v1_gate(x)).transpose(1, 2).unsqueeze(-1)
            return v + w * (v1 - v)
        gate = F.relu(self.v1_gate(x)).transpose(1, 2).unsqueeze(-1)
        if self.v1_resid_mode == 'convex_gate':
            w = gate / (1.0 + gate)
            return v + w * (v1 - v)
        return v + gate * v1

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor | None = None,
        attn_mask: torch.Tensor | PackedAttention | None = None,
        v1: torch.Tensor | None = None,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        if t == 0:
            return x.clone()
        qkv = self.qkv(x)
        if self.use_qkv_conv:
            qkv = _causal_dwconv4(qkv, self.qkv_conv_w, self.qkv_conv_b, conv_m1, conv_m2, conv_m3)
        q, k, v = (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        v = self._inject_v1(x, v, v1)
        if self.qk_rmsnorm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rope(q, k, pos_id=pos_id)
        if isinstance(attn_mask, PackedAttention):
            y = segmented_attention(q, k, v, attn_mask)
        elif attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))

    def forward_cached(
        self,
        x: torch.Tensor,
        layer_cache,
        *,
        start_pos: int,
        pos_id: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        key_valid_mask: torch.Tensor | None = None,
        v1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        if t == 0:
            return x.clone()
        qkv = self.qkv(x)
        if self.use_qkv_conv:
            qkv = _causal_dwconv4_cached(
                qkv, self.qkv_conv_w, self.qkv_conv_b, layer_cache.qkv_conv_state, valid_mask=valid_mask,
            )
        q, k, v = (
            qkv.view(b, t, 3, self.heads, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        v = self._inject_v1(x, v, v1)
        return self._run_attn_cached(
            q, k, v, b, t, c, layer_cache,
            start_pos=start_pos, pos_id=pos_id, valid_mask=valid_mask, key_valid_mask=key_valid_mask,
        )


class ShortGatedConvMixer(nn.Module):
    """Inductor-friendly 4-tap causal gated conv (configurable lag initialization, default lag-0 impulse)."""

    def __init__(self, dim: int, inner_dim: int = 768, kernel_size: int = 4, *,
                 init_lag: int = 0, init_lag_weights: tuple[float, ...] | list[float] | None = None):
        super().__init__()
        if kernel_size != 4:
            raise ValueError(f'Shift-sum ShortGatedConvMixer requires kernel_size=4, got {kernel_size}')
        if not 0 <= int(init_lag) < kernel_size:
            raise ValueError(f'init_lag must be in [0, {kernel_size - 1}], got {init_lag}')
        self.dim = int(dim)
        self.inner_dim = int(inner_dim)
        self.kernel_size = int(kernel_size)
        self.init_lag = int(init_lag)
        self.init_lag_weights = tuple(float(v) for v in init_lag_weights) if init_lag_weights is not None else None
        if self.init_lag_weights is not None and len(self.init_lag_weights) != self.kernel_size:
            raise ValueError(f'init_lag_weights must have length {self.kernel_size}')
        self.in_proj = nn.Linear(self.dim, 2 * self.inner_dim, bias=False)
        self.conv_w = nn.Parameter(torch.empty(self.inner_dim, self.kernel_size))
        self.conv_b = nn.Parameter(torch.zeros(self.inner_dim))
        self.out_proj = nn.Linear(self.inner_dim, self.dim, bias=True)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.conv_w, std=0.02)
        with torch.no_grad():
            if self.init_lag_weights is not None:
                # conv_w[:, 3 - lag] corresponds to p[:, 3 - lag : ..., :] (i.e., x[t - lag]).
                for lag, val in enumerate(self.init_lag_weights):
                    self.conv_w[:, self.kernel_size - 1 - lag].fill_(val)
            else:
                self.conv_w[:, self.kernel_size - 1 - self.init_lag].fill_(1.0)
        nn.init.zeros_(self.conv_b)

    def forward(
        self,
        x: torch.Tensor,
        conv_m1: torch.Tensor | None = None,
        conv_m2: torch.Tensor | None = None,
        conv_m3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        if t == 0:
            return x.clone()
        u, g = self.in_proj(x).chunk(2, dim=-1)
        p = F.pad(u, (0, 0, 3, 0))
        w = self.conv_w.to(u.dtype)
        lag1 = p[:, 2 : 2 + t, :]
        lag2 = p[:, 1 : 1 + t, :]
        lag3 = p[:, 0 : t, :]
        if conv_m1 is not None:
            dt = u.dtype
            lag1 = lag1 * conv_m1.to(dt)
            lag2 = lag2 * conv_m2.to(dt)
            lag3 = lag3 * conv_m3.to(dt)
        u_conv = (
            p[:, 3 : 3 + t, :] * w[:, 3]
            + lag1 * w[:, 2]
            + lag2 * w[:, 1]
            + lag3 * w[:, 0]
            + self.conv_b.to(u.dtype)
        )
        return self.out_proj(F.silu(u_conv) * F.silu(g))

    def forward_cached(
        self,
        x: torch.Tensor,
        layer_cache,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        if t == 0:
            return x.clone()
        u, g = self.in_proj(x).chunk(2, dim=-1)
        if valid_mask is not None:
            u = u * valid_mask.unsqueeze(-1).to(u.dtype)
        p = torch.cat([layer_cache.conv_state.to(u.dtype), u], dim=1)
        w = self.conv_w.to(u.dtype)
        u_conv = (
            p[:, 3 : 3 + t, :] * w[:, 3]
            + p[:, 2 : 2 + t, :] * w[:, 2]
            + p[:, 1 : 1 + t, :] * w[:, 1]
            + p[:, 0 : t, :] * w[:, 0]
            + self.conv_b.to(u.dtype)
        )
        layer_cache.conv_state.copy_(p[:, -3:, :].to(layer_cache.conv_state.dtype))
        return self.out_proj(F.silu(u_conv) * F.silu(g))
