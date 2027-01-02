"""Alloy model and optimizer parameter groups, adapted from the v4.7 training source."""
from __future__ import annotations

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from ._native.v4_mixers import (
    CanonSWA,
    GatedDeltaMultiDimField,
    LinearSphereGatedDeltaField,
    RotaryFullAttention,
    RotarySlidingWindowAttention,
    ShortGatedConvMixer,
    V1CaptureFullAttention,
    V1CaptureSWA,
    V1InjectFullAttention,
)

FIELD_INDICES = (2, 5, 8, 10)
SWA_INDICES = (1, 7)
ATTENTION_INDICES = (6, 9)
NO_DECAY_LEAF_NAMES = ('conv_w', 'k_conv_w', 'q_conv_w', 'qkv_conv_w')

def _make_norm(dim: int, norm_type: str) -> nn.Module:
    if norm_type == 'rmsnorm':
        return nn.RMSNorm(dim)
    if norm_type == 'layernorm':
        return nn.LayerNorm(dim)
    raise ValueError(f'unsupported norm_type {norm_type!r}; expected rmsnorm or layernorm')


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU feed-forward network with fused gate/up projection."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


def _make_ffn(dim: int, ff: int, ffn_type: str) -> nn.Module:
    if ffn_type == 'gelu':
        return nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim))
    if ffn_type == 'swiglu':
        return SwiGLUFFN(dim, ff)
    raise ValueError(f'unsupported ffn_type {ffn_type!r}; expected gelu or swiglu')


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in state.items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class AlloyModel(nn.Module):
    """Generalized Alloy v4.3/v4.4 hybrid model supporting arbitrary L/D/H/FF/norm/ffn/muP and forward_hidden()."""

    def __init__(
        self,
        *,
        dim: int = 512,
        layers: int = 12,
        heads: int = 8,
        ff: int = 2048,
        ffn_type: str = 'gelu',
        vocab: int = 32768,
        max_len: int = 2048,
        swa_window: int = 32,
        gconv_inner: int = 768,
        gconv_kernel: int = 4,
        rope_base: float = 10000.0,
        qk_rmsnorm: bool = False,
        qk_rmsnorm_per_head: bool = False,
        swa_qk_rmsnorm: bool = False,
        tie_embeddings: bool = False,
        embed_norm: bool = False,
        x0_resid: bool = False,
        x0_resid_mode: str = 'standard',
        peri_ln: bool = False,
        attn_qkv_conv: bool = False,
        v1_resid: bool = False,
        v1_gate_bias: float = 0.1,
        v1_resid_mode: str = 'relu',
        v1_target_layers: tuple[int, ...] | None = None,
        field_key_act: str = 'silu',
        field_erase_mode: str = 'standard',
        field_output_gate: bool = False,
        field_output_gate_bias: float = 1.5,
        field_recompute_mode: str = 'none',
        eod_field_reset: bool = False,
        eod_token_id: int = 4,
        use_e1_fix: bool = False,
        attn_rope_frac: float = 1.0,
        field_indices: tuple[int, ...] = FIELD_INDICES,
        swa_indices: tuple[int, ...] = SWA_INDICES,
        attention_indices: tuple[int, ...] = ATTENTION_INDICES,
        norm_type: str = 'rmsnorm',
        mup_base_dim: int | None = None,
        mup_base_layers: int = 12,
        layer_init_overrides: dict | None = None,
        init_mode: str = 'legacy',
        seed: int = 2801,
    ):
        super().__init__()
        if layers < 1 or dim % heads:
            raise ValueError('layers must be >= 1 and dim divisible by heads')
        if ffn_type not in ('gelu', 'swiglu'):
            raise ValueError(f'unsupported ffn_type {ffn_type!r}; expected gelu or swiglu')
        if field_key_act not in ('silu', 'linear_sphere'):
            raise ValueError(f'unsupported field_key_act {field_key_act!r}; expected silu or linear_sphere')
        if x0_resid_mode not in ('standard', 'clean_no_l0', 'early_only'):
            raise ValueError(f'unsupported x0_resid_mode {x0_resid_mode!r}')
        if init_mode not in ('legacy', 'param_hash'):
            raise ValueError(f'unsupported init_mode {init_mode!r}; expected legacy or param_hash')
        self.init_mode = str(init_mode)
        self.dim = int(dim)
        self.layers = int(layers)
        self.heads = int(heads)
        self.ff = int(ff)
        self.ffn_type = str(ffn_type)
        self.vocab = int(vocab)
        self.max_len = int(max_len)
        self.swa_window = int(swa_window)
        self.gconv_inner = int(gconv_inner)
        self.gconv_kernel = int(gconv_kernel)
        self.rope_base = float(rope_base)
        self.qk_rmsnorm = bool(qk_rmsnorm)
        self.qk_rmsnorm_per_head = bool(qk_rmsnorm_per_head)
        self.swa_qk_rmsnorm = bool(swa_qk_rmsnorm)
        self.tie_embeddings = bool(tie_embeddings)
        self.embed_norm_enabled = bool(embed_norm)
        self.x0_resid = bool(x0_resid)
        self.x0_resid_mode = str(x0_resid_mode)
        self.peri_ln = bool(peri_ln)
        self.attn_qkv_conv = bool(attn_qkv_conv)
        self.v1_resid = bool(v1_resid)
        self.v1_gate_bias = float(v1_gate_bias)
        self.v1_resid_mode = str(v1_resid_mode)
        self.v1_target_layers = None if v1_target_layers is None else tuple(int(i) for i in v1_target_layers)
        self.field_key_act = str(field_key_act)
        self.field_erase_mode = str(field_erase_mode)
        self.field_output_gate = bool(field_output_gate)
        self.field_output_gate_bias = float(field_output_gate_bias)
        self.field_recompute_mode = str(field_recompute_mode)
        self.eod_field_reset = bool(eod_field_reset)
        self.eod_token_id = int(eod_token_id)
        self.use_e1_fix = bool(use_e1_fix)
        self.attn_rope_frac = float(attn_rope_frac)
        self.norm_type = str(norm_type)
        self.mup_base_dim = None if mup_base_dim is None else int(mup_base_dim)
        self.mup_base_layers = int(mup_base_layers)
        self.positional = False
        self.local_prev = None
        self.field_indices = tuple(int(i) for i in field_indices)
        self.swa_indices = tuple(int(i) for i in swa_indices)
        self.attention_indices = tuple(int(i) for i in attention_indices)
        assigned = set(self.field_indices) | set(self.swa_indices) | set(self.attention_indices)
        if len(assigned) != len(self.field_indices) + len(self.swa_indices) + len(self.attention_indices):
            raise ValueError('overlapping mixer indices')
        self.local_mixer_indices = tuple(i for i in range(self.layers) if i not in assigned)
        if self.v1_resid:
            self.v1_source_index = self.swa_indices[0] if self.swa_indices else (self.attention_indices[0] if self.attention_indices else -1)
        else:
            self.v1_source_index = -1
        if self.v1_target_layers is not None and self.v1_source_index >= 0:
            self.v1_target_indices = frozenset(
                i for i in self.v1_target_layers if i in self.attention_indices and i > self.v1_source_index
            )
        else:
            self.v1_target_indices = frozenset(
                i for i in self.attention_indices if self.v1_source_index >= 0 and i > self.v1_source_index
            )

        overrides = layer_init_overrides or {}

        def _ovr(idx: int) -> dict:
            if idx in overrides:
                return dict(overrides[idx])
            if str(idx) in overrides:
                return dict(overrides[str(idx)])
            return {}

        self.embedding = nn.Embedding(self.vocab, self.dim)
        self.embed_norm = _make_norm(self.dim, self.norm_type) if self.embed_norm_enabled else None
        if self.x0_resid:
            self.resid_lambdas = nn.Parameter(torch.ones(self.layers, dtype=torch.float32))
            x0_init = torch.full((self.layers,), 0.1, dtype=torch.float32)
            x0_init[0] = 0.0
            if self.x0_resid_mode == 'early_only':
                x0_init[self.layers // 2 :] = 0.0
            self.x0_lambdas = nn.Parameter(x0_init)
            if self.x0_resid_mode != 'standard':
                mask = torch.ones((self.layers,), dtype=torch.float32)
                mask[0] = 0.0
                if self.x0_resid_mode == 'early_only':
                    mask[self.layers // 2 :] = 0.0
                self.register_buffer('x0_mask', mask, persistent=False)
            else:
                self.x0_mask = None
        else:
            self.resid_lambdas = None
            self.x0_lambdas = None
            self.x0_mask = None
        self.mixers = nn.ModuleList()
        self.norms1 = nn.ModuleList()
        self.norms2 = nn.ModuleList()
        self.ffns = nn.ModuleList()
        self.post_norms1 = nn.ModuleList() if self.peri_ln else None
        self.post_norms2 = nn.ModuleList() if self.peri_ln else None
        post_norm_init = 1.0 / math.sqrt(2.0 * self.layers)

        def _build_field_mixer(idx: int, ov: dict):
            if self.field_key_act == 'linear_sphere':
                return LinearSphereGatedDeltaField(
                    self.dim, heads=self.heads, cells=32, seed=seed + 1000 + idx, gate_bias=-2.0,
                    decay_bias_schedule=ov.get('decay_bias_schedule'),
                    write_gate_bias_schedule=ov.get('write_gate_bias_schedule'),
                    k_conv_lag_bias=ov.get('k_conv_lag_bias'),
                    use_e1_fix=self.use_e1_fix,
                    erase_mode=self.field_erase_mode,
                    recompute_mode=self.field_recompute_mode,
                    output_gate=self.field_output_gate,
                    output_gate_bias=self.field_output_gate_bias,
                )
            return GatedDeltaMultiDimField(
                self.dim, heads=self.heads, cells=32, seed=seed + 1000 + idx, gate_bias=-2.0,
                decay_bias_schedule=ov.get('decay_bias_schedule'),
                write_gate_bias_schedule=ov.get('write_gate_bias_schedule'),
                k_conv_lag_bias=ov.get('k_conv_lag_bias'),
            )

        for idx in range(self.layers):
            ov = _ovr(idx)
            if idx in self.field_indices:
                mixer = _build_field_mixer(idx, ov)
            elif idx in self.swa_indices:
                if idx == self.v1_source_index:
                    mixer = V1CaptureSWA(
                        self.dim, self.heads, window=swa_window, max_len=max_len,
                        rope_base=self.rope_base, qkv_conv=self.attn_qkv_conv,
                        qk_rmsnorm=self.swa_qk_rmsnorm, qk_rmsnorm_per_head=self.qk_rmsnorm_per_head,
                    )
                elif self.attn_qkv_conv:
                    mixer = CanonSWA(
                        self.dim, self.heads, window=swa_window, max_len=max_len,
                        rope_base=self.rope_base, qkv_conv=True,
                        qk_rmsnorm=self.swa_qk_rmsnorm, qk_rmsnorm_per_head=self.qk_rmsnorm_per_head,
                    )
                else:
                    mixer = RotarySlidingWindowAttention(
                        self.dim, self.heads, window=swa_window, max_len=max_len, rope_base=self.rope_base,
                        qk_rmsnorm=self.swa_qk_rmsnorm, qk_rmsnorm_per_head=self.qk_rmsnorm_per_head,
                    )
            elif idx in self.attention_indices:
                if idx == self.v1_source_index:
                    mixer = V1CaptureFullAttention(
                        self.dim, self.heads, max_len=max_len, rope_base=self.rope_base,
                        rope_frac=self.attn_rope_frac, qk_rmsnorm=self.qk_rmsnorm,
                        qk_rmsnorm_per_head=self.qk_rmsnorm_per_head,
                        qkv_conv=self.attn_qkv_conv,
                    )
                elif idx in self.v1_target_indices:
                    mixer = V1InjectFullAttention(
                        self.dim, self.heads, max_len=max_len, rope_base=self.rope_base,
                        rope_frac=self.attn_rope_frac, qk_rmsnorm=self.qk_rmsnorm,
                        qk_rmsnorm_per_head=self.qk_rmsnorm_per_head,
                        v1_gate_bias=self.v1_gate_bias, v1_resid_mode=self.v1_resid_mode,
                        qkv_conv=self.attn_qkv_conv,
                    )
                else:
                    mixer = RotaryFullAttention(
                        self.dim, self.heads, max_len=max_len, rope_base=self.rope_base,
                        rope_frac=self.attn_rope_frac, qk_rmsnorm=self.qk_rmsnorm,
                        qk_rmsnorm_per_head=self.qk_rmsnorm_per_head,
                        qkv_conv=self.attn_qkv_conv,
                    )
            else:
                mixer = ShortGatedConvMixer(
                    self.dim, inner_dim=gconv_inner, kernel_size=gconv_kernel,
                    init_lag=ov.get('init_lag', 0),
                    init_lag_weights=ov.get('init_lag_weights'),
                )
            self.mixers.append(mixer)
            self.norms1.append(_make_norm(self.dim, self.norm_type))
            self.norms2.append(_make_norm(self.dim, self.norm_type))
            if self.post_norms1 is not None and self.post_norms2 is not None:
                pn1 = _make_norm(self.dim, self.norm_type)
                pn2 = _make_norm(self.dim, self.norm_type)
                nn.init.constant_(pn1.weight, post_norm_init)
                nn.init.constant_(pn2.weight, post_norm_init)
                self.post_norms1.append(pn1)
                self.post_norms2.append(pn2)
            self.ffns.append(_make_ffn(self.dim, self.ff, self.ffn_type))

        self.final_norm = _make_norm(self.dim, self.norm_type)
        self.lm_head = nn.Linear(self.dim, self.vocab, bias=False)

        self.apply(self._init)
        if self.tie_embeddings:
            self.lm_head.weight = self.embedding.weight
        for idx in range(self.layers):
            ov = _ovr(idx)
            if idx in self.field_indices:
                self.mixers[idx] = _build_field_mixer(idx, ov)
            elif idx in self.swa_indices:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed + 500 + idx)
                    self.mixers[idx].apply(self._init)
                    if getattr(self.mixers[idx], 'q_norm', None) is not None:
                        nn.init.ones_(self.mixers[idx].q_norm.weight)
                        nn.init.ones_(self.mixers[idx].k_norm.weight)
            elif idx in self.attention_indices:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed + 900 + idx)
                    self.mixers[idx].apply(self._init)
                    if getattr(self.mixers[idx], 'q_norm', None) is not None:
                        nn.init.ones_(self.mixers[idx].q_norm.weight)
                        nn.init.ones_(self.mixers[idx].k_norm.weight)
                    if isinstance(self.mixers[idx], V1InjectFullAttention) and self.mixers[idx].v1_gate is not None:
                        nn.init.constant_(self.mixers[idx].v1_gate.bias, self.v1_gate_bias)
            else:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed + 700 + idx)
                    self.mixers[idx] = ShortGatedConvMixer(
                        self.dim, inner_dim=gconv_inner, kernel_size=gconv_kernel,
                        init_lag=ov.get('init_lag', 0),
                        init_lag_weights=ov.get('init_lag_weights'),
                    )

        if self.init_mode == 'param_hash':
            self._apply_param_hash_init(seed, post_norm_init=post_norm_init)

        if self.mup_base_dim is not None:
            w_scale = math.sqrt(float(self.mup_base_dim) / float(self.dim))
            d_scale = math.sqrt(float(self.mup_base_layers) / float(self.layers))
            if w_scale != 1.0 or d_scale != 1.0:
                res_params = {id(self.mixers[i].out.weight) for i in (self.field_indices + self.swa_indices + self.attention_indices)}
                res_params |= {id(self.mixers[i].out_proj.weight) for i in self.local_mixer_indices}
                for ffn in self.ffns:
                    res_params.add(id(ffn.down.weight if isinstance(ffn, SwiGLUFFN) else ffn[2].weight))
                with torch.no_grad():
                    for name, param in self.named_parameters():
                        parts = name.split('.')
                        if name == 'embedding.weight' or param.ndim < 2 or id(param) in res_params:
                            continue
                        if len(parts) >= 2 and parts[-2] in ('q_norm', 'k_norm'):
                            continue
                        # Scale 2D hidden, lm_head, and field decay_gate.weight by sqrt(base_dim / dim).
                        if name.rsplit('.', 1)[-1] == 'weight':
                            param.mul_(w_scale)
                    for p_id_mod in (
                        [self.mixers[i].out.weight for i in (self.field_indices + self.swa_indices + self.attention_indices)]
                        + [self.mixers[i].out_proj.weight for i in self.local_mixer_indices]
                        + [ffn.down.weight if isinstance(ffn, SwiGLUFFN) else ffn[2].weight for ffn in self.ffns]
                    ):
                        p_id_mod.mul_(w_scale * d_scale)

        self.execution_order = tuple(range(self.layers))
        self.arm = f'alloy_v4_3_{self.norm_type}_notau_untied'

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, 'bias', None) is not None:
                nn.init.zeros_(m.bias)

    @torch.no_grad()
    def _apply_param_hash_init(self, seed: int, *, post_norm_init: float) -> None:
        """Deterministically initialize each named tensor from hash(seed, name)."""
        def _gen(name: str) -> torch.Generator:
            s64 = int.from_bytes(hashlib.blake2b(f'{seed}:{name}'.encode('utf-8'), digest_size=8).digest(), 'little')
            return torch.Generator(device='cpu').manual_seed(s64)

        for name, param in self.named_parameters():
            if name == 'lm_head.weight' and self.tie_embeddings:
                continue
            parts = name.split('.')
            leaf = parts[-1]
            if name in ('resid_lambdas', 'x0_lambdas'):
                continue
            if parts[0] in ('norms1', 'norms2', 'embed_norm', 'final_norm') or (
                len(parts) >= 2 and parts[-2] in ('q_norm', 'k_norm')
            ):
                if leaf == 'weight':
                    param.fill_(1.0)
                elif leaf == 'bias':
                    param.zero_()
                continue
            if parts[0] in ('post_norms1', 'post_norms2'):
                if leaf == 'weight':
                    param.fill_(post_norm_init)
                elif leaf == 'bias':
                    param.zero_()
                continue
            if len(parts) >= 3 and parts[0] == 'mixers':
                idx = int(parts[1])
                if idx in self.field_indices or leaf in ('qkv_conv_w', 'qkv_conv_b', 'conv_w', 'conv_b'):
                    continue
                if parts[2] == 'v1_gate' and leaf == 'bias':
                    param.fill_(self.v1_gate_bias)
                    continue
                if parts[2] == 'o_gate' and leaf == 'bias':
                    param.fill_(self.mixers[idx].output_gate_bias)
                    continue
            if leaf == 'bias':
                param.zero_()
            else:
                gen = _gen(name)
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.02
                param.copy_(vals.to(dtype=param.dtype, device=param.device))

        # Re-initialize conv/field parameter weights deterministically per layer index
        for idx, mixer in enumerate(self.mixers):
            if idx in self.field_indices:
                for sub_name, sub_p in mixer.named_parameters():
                    if sub_name in ('k_proj.weight', 'q_proj.weight', 'value.weight', 'out.weight', 'write_gate.weight', 'decay_gate.weight', 'o_gate.weight'):
                        gen = _gen(f'mixers.{idx}.{sub_name}')
                        vals = torch.randn(sub_p.shape, generator=gen, dtype=torch.float32) * 0.02
                        sub_p.copy_(vals.to(dtype=sub_p.dtype, device=sub_p.device))
                    elif sub_name in ('value.bias', 'out.bias'):
                        sub_p.zero_()
            elif hasattr(mixer, 'conv_w'):
                gen = _gen(f'mixers.{idx}.conv_w')
                vals = torch.randn(mixer.conv_w.shape, generator=gen, dtype=torch.float32) * 0.02
                mixer.conv_w.copy_(vals.to(dtype=mixer.conv_w.dtype, device=mixer.conv_w.device))
                if getattr(mixer, 'init_lag_weights', None) is not None:
                    for lag, val in enumerate(mixer.init_lag_weights):
                        mixer.conv_w[:, mixer.kernel_size - 1 - lag].fill_(val)
                else:
                    mixer.conv_w[:, mixer.kernel_size - 1 - mixer.init_lag].fill_(1.0)

    def _call_mixer(
        self,
        index: int,
        h: torch.Tensor,
        pack: dict | None,
        v1: torch.Tensor | None = None,
        field_keep_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mixer = self.mixers[index]
        conv_args = (
            (pack['conv_m1'], pack['conv_m2'], pack['conv_m3'])
            if (pack is not None and getattr(mixer, 'use_qkv_conv', False))
            else ()
        )
        if pack is None:
            if index in self.field_indices and field_keep_override is not None:
                return mixer(h, None, None, None, field_keep_override), v1
            if index == self.v1_source_index:
                return mixer(h)
            if index in self.v1_target_indices:
                return mixer(h, v1=v1), v1
            return mixer(h), v1
        if index in self.field_indices:
            fk = pack['field_keep']
            if field_keep_override is not None:
                fk = field_keep_override if fk is None else (fk * field_keep_override)
            return mixer(
                h, pack['conv_m1'], pack['conv_m2'], pack['conv_m3'], fk
            ), v1
        if index in self.attention_indices:
            if pack.get('attn_mask') is None:
                raise ValueError(f'Packed forward on full-attention layer {index} requires attn_mask in pack context')
            if index == self.v1_source_index:
                return mixer(h, pack['pos_id'], pack['attn_mask'], *conv_args)
            if index in self.v1_target_indices:
                return mixer(h, pack['pos_id'], pack['attn_mask'], v1, *conv_args), v1
            return mixer(h, pack['pos_id'], pack['attn_mask'], *conv_args), v1
        if index in self.swa_indices:
            if pack.get('swa_mask') is None:
                raise ValueError(f'Packed forward on SWA layer {index} requires swa_mask in pack context')
            if index == self.v1_source_index:
                return mixer(h, pack['pos_id'], pack['swa_mask'], *conv_args)
            return mixer(h, pack['pos_id'], pack['swa_mask'], *conv_args), v1
        return mixer(h, pack['conv_m1'], pack['conv_m2'], pack['conv_m3']), v1

    def allocate_cache(
        self,
        *,
        batch_size: int = 1,
        max_cache_len: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        """Allocate a HybridInferenceCache matching this model's mixer topology."""
        from .inference import HybridInferenceCache
        return HybridInferenceCache.allocate(
            self,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            dtype=dtype,
            device=device,
        )

    def _forward_hidden_cached(
        self,
        tokens: torch.Tensor,
        cache,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if torch.is_grad_enabled():
            raise RuntimeError('HybridInferenceCache is inference-only; use torch.inference_mode() or torch.no_grad()')
        b, t = tokens.shape
        if b != cache.batch_size:
            raise ValueError(f'tokens batch_size {b} != cache batch_size {cache.batch_size}')
        if valid_mask is not None:
            if valid_mask.shape != (b, t):
                raise ValueError(f'valid_mask shape {tuple(valid_mask.shape)} != {(b, t)}')
            valid_mask = valid_mask.to(device=tokens.device, dtype=torch.bool)
            if t > 1:
                # Fold the all-valid check into the existing validation sync.
                right = (valid_mask[:, :-1] & ~valid_mask[:, 1:]).any()
                if torch.compiler.is_compiling() or (
                    tokens.is_cuda and torch.cuda.is_current_stream_capturing()
                ):
                    torch._assert_async(~right, 'right padding is unsupported')
                else:
                    invalid, complete = torch.stack((right, valid_mask.all())).tolist()
                    if invalid:
                        raise ValueError('forward_cached requires left-padded or all-valid masks; right padding is unsupported')
                    if complete and cache.key_valid_mask is None:
                        valid_mask = None
        if t == 0:
            x = self.embedding(tokens)
            if self.embed_norm is not None:
                x = self.embed_norm(x)
            return self.final_norm(x)

        start_pos = cache.seq_len
        end_pos = start_pos + t
        if valid_mask is None and cache.key_valid_mask is None:
            pos_id = None
            key_valid_slice = None
            next_row_pos = cache.row_pos + t
        else:
            cur_valid = (
                valid_mask
                if valid_mask is not None
                else torch.ones((b, t), device=tokens.device, dtype=torch.bool)
            )
            cache.ensure_key_valid_capacity(end_pos)
            cache.key_valid_mask[:, start_pos:end_pos] = cur_valid
            key_valid_slice = cache.key_valid_mask[:, :end_pos]
            prefix_counts = cur_valid.to(torch.long).cumsum(dim=1) - 1
            pos_id = torch.where(cur_valid, cache.row_pos[:, None] + prefix_counts, 0)
            next_row_pos = cache.row_pos + cur_valid.to(torch.long).sum(dim=1)

        x = self.embedding(tokens)
        if self.embed_norm is not None:
            x = self.embed_norm(x)
        x0 = x
        has_x0 = self.resid_lambdas is not None and self.x0_lambdas is not None
        eff_x0 = (self.x0_lambdas * self.x0_mask) if (has_x0 and self.x0_mask is not None) else self.x0_lambdas
        eod_keep = None
        if self.eod_field_reset and self.field_indices:
            eod_keep = torch.ones((b, t), device=tokens.device, dtype=torch.float32)
            eod_keep[:, 0] = (~cache.prev_was_eod).to(torch.float32)
            if t > 1:
                eod_keep[:, 1:] = (tokens[:, :-1] != self.eod_token_id).to(torch.float32)
        v1 = None
        for index in self.execution_order:
            if has_x0:
                x = self.resid_lambdas[index].to(x.dtype) * x + eff_x0[index].to(x.dtype) * x0
            h = self.norms1[index](x)
            mixer = self.mixers[index]
            lc = cache.layers[index]
            if index in self.field_indices:
                mixer_out = mixer.forward_cached(h, lc, valid_mask=valid_mask, field_keep=eod_keep)
            elif index in self.swa_indices:
                if index == self.v1_source_index:
                    mixer_out, v1 = mixer.forward_cached(
                        h, lc, start_pos=start_pos, pos_id=pos_id, valid_mask=valid_mask,
                    )
                else:
                    mixer_out = mixer.forward_cached(
                        h, lc, start_pos=start_pos, pos_id=pos_id, valid_mask=valid_mask,
                    )
            elif index in self.attention_indices:
                if index == self.v1_source_index:
                    mixer_out, v1 = mixer.forward_cached(
                        h, lc, start_pos=start_pos, pos_id=pos_id,
                        valid_mask=valid_mask, key_valid_mask=key_valid_slice,
                    )
                elif index in self.v1_target_indices:
                    mixer_out = mixer.forward_cached(
                        h, lc, start_pos=start_pos, pos_id=pos_id,
                        valid_mask=valid_mask, key_valid_mask=key_valid_slice, v1=v1,
                    )
                else:
                    mixer_out = mixer.forward_cached(
                        h, lc, start_pos=start_pos, pos_id=pos_id,
                        valid_mask=valid_mask, key_valid_mask=key_valid_slice,
                    )
            else:
                mixer_out = mixer.forward_cached(h, lc, valid_mask=valid_mask)
            if self.post_norms1 is not None:
                mixer_out = self.post_norms1[index](mixer_out)
            x = x + mixer_out
            ffn_out = self.ffns[index](self.norms2[index](x))
            if self.post_norms2 is not None:
                ffn_out = self.post_norms2[index](ffn_out)
            x = x + ffn_out

        cache.seq_len = end_pos
        cache.row_pos = next_row_pos
        if self.eod_field_reset and self.field_indices:
            if valid_mask is None:
                cache.prev_was_eod = (tokens[:, -1] == self.eod_token_id).contiguous()
            else:
                is_eod_last = tokens[:, -1] == self.eod_token_id
                v_last = valid_mask[:, -1]
                cache.prev_was_eod = torch.where(v_last, is_eod_last, cache.prev_was_eod).contiguous()
        return self.final_norm(x)

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        pack: dict | None = None,
        *,
        cache=None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if cache is not None:
            if pack is not None:
                raise ValueError('cache and pack cannot be used together')
            return self._forward_hidden_cached(tokens, cache, valid_mask=valid_mask)
        if valid_mask is not None:
            raise ValueError('valid_mask requires cache')
        embed_fn = getattr(self, '_compiled_embed_norm', None)
        pre_fn = getattr(self, '_compiled_pre_mixer', None)
        norm1_fn = getattr(self, '_compiled_norm1', None)
        post_ffn_fn = getattr(self, '_compiled_post_mixer_ffn', None)
        post_ffn_kind = getattr(self, '_compiled_post_mixer_ffn_kind', None)
        post_next_pre_fn = getattr(self, '_compiled_post_next_pre_fn', None)

        has_x0 = self.resid_lambdas is not None and self.x0_lambdas is not None
        eff_x0 = (self.x0_lambdas * self.x0_mask) if (has_x0 and self.x0_mask is not None) else self.x0_lambdas
        eod_keep = None
        if self.eod_field_reset and self.field_indices:
            eod_keep = torch.ones((tokens.shape[0], tokens.shape[1]), device=tokens.device, dtype=torch.float32)
            if tokens.shape[1] > 1:
                eod_keep[:, 1:] = (tokens[:, :-1] != self.eod_token_id).to(torch.float32)
        has_peri = self.post_norms1 is not None and self.post_norms2 is not None
        can_use_compiled_pre = (pre_fn is not None) if has_x0 else (norm1_fn is not None)
        can_use_compiled_post = (
            post_ffn_fn is not None
            and (
                (has_peri and post_ffn_kind == 'peri_swiglu')
                or (not has_peri and post_ffn_kind in ('swiglu', 'gelu'))
            )
        )

        v1 = None
        if can_use_compiled_pre and can_use_compiled_post:
            if self.embed_norm is not None and embed_fn is not None:
                x = embed_fn(tokens, self.embedding.weight, self.embed_norm.weight)
            else:
                x = self.embedding(tokens)
                if self.embed_norm is not None:
                    x = self.embed_norm(x)
            x0 = x
            resid_list = self.resid_lambdas.unbind(0) if has_x0 else None
            x0_list = eff_x0.unbind(0) if has_x0 else None
            if (
                post_next_pre_fn is not None
                and has_x0
                and has_peri
                and post_ffn_kind == 'peri_swiglu'
                and (getattr(self, '_fp8_cache', None) is None or not self.training or getattr(self, '_fp8_post_next_pre_ready', False))
            ):
                order = self.execution_order
                n_layers = len(order)
                idx0 = order[0]
                x, h = pre_fn(x, x0, resid_list[idx0], x0_list[idx0], self.norms1[idx0].weight)
                for pos in range(n_layers):
                    index = order[pos]
                    mixer_out, v1 = self._call_mixer(index, h, pack, v1, field_keep_override=eod_keep)
                    ffn = self.ffns[index]
                    if pos + 1 < n_layers:
                        nxt = order[pos + 1]
                        x, h = post_next_pre_fn(
                            x,
                            mixer_out,
                            self.post_norms1[index].weight,
                            self.norms2[index].weight,
                            ffn.gate_up.weight,
                            ffn.down.weight,
                            self.post_norms2[index].weight,
                            x0,
                            resid_list[nxt],
                            x0_list[nxt],
                            self.norms1[nxt].weight,
                        )
                    else:
                        x = post_ffn_fn(
                            x,
                            mixer_out,
                            self.post_norms1[index].weight,
                            self.norms2[index].weight,
                            ffn.gate_up.weight,
                            ffn.down.weight,
                            self.post_norms2[index].weight,
                        )
                return self.final_norm(x)

            for index in self.execution_order:
                if has_x0:
                    x, h = pre_fn(x, x0, resid_list[index], x0_list[index], self.norms1[index].weight)
                else:
                    h = norm1_fn(x, self.norms1[index].weight)
                mixer_out, v1 = self._call_mixer(index, h, pack, v1, field_keep_override=eod_keep)
                ffn = self.ffns[index]
                norm2_w = self.norms2[index].weight
                if post_ffn_kind == 'peri_swiglu':
                    x = post_ffn_fn(
                        x,
                        mixer_out,
                        self.post_norms1[index].weight,
                        norm2_w,
                        ffn.gate_up.weight,
                        ffn.down.weight,
                        self.post_norms2[index].weight,
                    )
                elif post_ffn_kind == 'swiglu':
                    x = post_ffn_fn(x, mixer_out, norm2_w, ffn.gate_up.weight, ffn.down.weight)
                else:
                    x = post_ffn_fn(
                        x,
                        mixer_out,
                        norm2_w,
                        ffn[0].weight,
                        ffn[0].bias,
                        ffn[2].weight,
                        ffn[2].bias,
                    )
            return self.final_norm(x)

        x = self.embedding(tokens)
        if self.embed_norm is not None:
            x = self.embed_norm(x)
        x0 = x
        ffn_blocks = getattr(self, '_compiled_ffn_blocks', None)
        for index in self.execution_order:
            if has_x0:
                x = self.resid_lambdas[index].to(x.dtype) * x + eff_x0[index].to(x.dtype) * x0
            mixer_out, v1 = self._call_mixer(index, self.norms1[index](x), pack, v1, field_keep_override=eod_keep)
            if self.post_norms1 is not None:
                mixer_out = self.post_norms1[index](mixer_out)
            x = x + mixer_out
            if ffn_blocks is not None and self.post_norms2 is None:
                x = ffn_blocks[index](x)
            else:
                ffn_out = self.ffns[index](self.norms2[index](x))
                if self.post_norms2 is not None:
                    ffn_out = self.post_norms2[index](ffn_out)
                x = x + ffn_out
        return self.final_norm(x)

    def forward(
        self,
        tokens: torch.Tensor,
        pack: dict | None = None,
        *,
        cache=None,
        valid_mask: torch.Tensor | None = None,
        last_only: bool = False,
    ) -> torch.Tensor:
        hidden = self.forward_hidden(tokens, pack=pack, cache=cache, valid_mask=valid_mask)
        if last_only:
            return self.lm_head(hidden[:, -1:, :])
        return self.lm_head(hidden)


def is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    """Exclude 1D tensors, biases, QK-RMSNorm weights, retention thresholds, and conv kernels from weight decay."""
    parts = name.split('.')
    leaf = parts[-1]
    return (
        param.ndim < 2
        or leaf == 'bias'
        or leaf in NO_DECAY_LEAF_NAMES
        or (len(parts) >= 2 and parts[-2] in ('q_norm', 'k_norm'))
    )


def parameter_groups(
    model,
    *,
    weight_decay: float = 0.1,
    mup_base_dim: int | None = None,
    optimizer: str = 'adamw',
):
    """Partition model parameters into AdamW or HybridMuonNS5 groups (with optional muP lr_scale)."""
    wd = float(weight_decay)
    if optimizer not in ('adamw', 'hybrid_muon'):
        raise ValueError(f'unsupported optimizer {optimizer!r}; expected adamw or hybrid_muon')

    if optimizer == 'hybrid_muon':
        tiny_gate_parents = ('write_gate', 'decay_gate', 'v1_gate', 'o_gate')
        embed_roots = ('embedding', 'lm_head')
        hidden_lr_scale = 1.0 if mup_base_dim is None else (float(mup_base_dim) / float(model.dim))

        buckets: dict[tuple[str, float, float, int], tuple[list, list]] = {}

        def _add(opt_kind: str, group_wd: float, lr_scale: float, split_chunks: int, n: str, p: torch.Tensor):
            key = (opt_kind, group_wd, lr_scale, split_chunks)
            if key not in buckets:
                buckets[key] = ([], [])
            buckets[key][0].append(p)
            buckets[key][1].append(n)

        for name, param in model.named_parameters():
            if is_no_decay_param(name, param):
                _add('adamw', 0.0, 1.0, 1, name, param)
                continue
            parts = name.split('.')
            parent = parts[-2] if len(parts) >= 2 else ''
            root = parts[0]
            if root in embed_roots:
                _add('adamw', wd, 1.0, 1, name, param)
            elif param.ndim != 2 or parent in tiny_gate_parents:
                _add('adamw', wd, hidden_lr_scale, 1, name, param)
            elif parent in ('gate_up', 'in_proj'):
                _add('muon', wd, hidden_lr_scale, 2, name, param)
            elif parent == 'qkv':
                _add('muon', wd, hidden_lr_scale, 3, name, param)
            else:
                _add('muon', wd, hidden_lr_scale, 1, name, param)

        groups = []
        ordered_names = []
        for (opt_kind, group_wd, lr_scale, split_chunks), (ps, ns) in buckets.items():
            grp = dict(
                params=ps,
                weight_decay=group_wd,
                lr_scale=lr_scale,
                opt_kind=opt_kind,
            )
            if opt_kind == 'muon':
                grp['split_chunks'] = split_chunks
            groups.append(grp)
            ordered_names.extend(ns)
        return groups, ordered_names

    if mup_base_dim is None:
        decay_params, decay_names = [], []
        no_decay_params, no_decay_names = [], []
        for name, param in model.named_parameters():
            if is_no_decay_param(name, param):
                no_decay_params.append(param)
                no_decay_names.append(name)
            else:
                decay_params.append(param)
                decay_names.append(name)
        groups = [
            dict(params=decay_params, weight_decay=wd),
            dict(params=no_decay_params, weight_decay=0.0),
        ]
        return groups, decay_names + no_decay_names

    hidden_lr_scale = float(mup_base_dim) / float(model.dim)
    emb_params, emb_names = [], []
    decay_params, decay_names = [], []
    no_decay_params, no_decay_names = [], []
    for name, param in model.named_parameters():
        if is_no_decay_param(name, param):
            no_decay_params.append(param)
            no_decay_names.append(name)
        elif name == 'embedding.weight':
            emb_params.append(param)
            emb_names.append(name)
        else:
            decay_params.append(param)
            decay_names.append(name)
    groups = []
    ordered_names = []
    if emb_params:
        groups.append(dict(params=emb_params, weight_decay=wd, lr_scale=1.0))
        ordered_names.extend(emb_names)
    if decay_params:
        groups.append(dict(params=decay_params, weight_decay=wd, lr_scale=hidden_lr_scale))
        ordered_names.extend(decay_names)
    if no_decay_params:
        groups.append(dict(params=no_decay_params, weight_decay=0.0, lr_scale=1.0))
        ordered_names.extend(no_decay_names)
    return groups, ordered_names
