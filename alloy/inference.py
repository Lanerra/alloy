"""Hybrid inference cache (conv ring buffers + SWA window + FP32 R-state + A KV cache) and generation helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass
class ConvLayerCache:
    conv_state: torch.Tensor

    def reset(self) -> None:
        self.conv_state.zero_()

    def select_rows(self, idx: torch.Tensor) -> None:
        self.conv_state = self.conv_state[idx].contiguous()

    def memory_bytes(self) -> int:
        return self.conv_state.numel() * self.conv_state.element_size()


@dataclass
class FieldLayerCache:
    field_state: torch.Tensor
    k_conv_state: torch.Tensor
    q_conv_state: torch.Tensor

    def reset(self) -> None:
        self.field_state.zero_()
        self.k_conv_state.zero_()
        self.q_conv_state.zero_()

    def select_rows(self, idx: torch.Tensor) -> None:
        self.field_state = self.field_state[idx].contiguous()
        self.k_conv_state = self.k_conv_state[idx].contiguous()
        self.q_conv_state = self.q_conv_state[idx].contiguous()

    def memory_bytes(self) -> int:
        return (
            self.field_state.numel() * self.field_state.element_size()
            + self.k_conv_state.numel() * self.k_conv_state.element_size()
            + self.q_conv_state.numel() * self.q_conv_state.element_size()
        )


@dataclass
class SWALayerCache:
    k_win: torch.Tensor
    v_win: torch.Tensor
    win_valid: torch.Tensor
    qkv_conv_state: torch.Tensor | None = None

    def reset(self) -> None:
        self.k_win.zero_()
        self.v_win.zero_()
        self.win_valid.zero_()
        if self.qkv_conv_state is not None:
            self.qkv_conv_state.zero_()

    def select_rows(self, idx: torch.Tensor) -> None:
        self.k_win = self.k_win[idx].contiguous()
        self.v_win = self.v_win[idx].contiguous()
        self.win_valid = self.win_valid[idx].contiguous()
        if self.qkv_conv_state is not None:
            self.qkv_conv_state = self.qkv_conv_state[idx].contiguous()

    def memory_bytes(self) -> int:
        total = (
            self.k_win.numel() * self.k_win.element_size()
            + self.v_win.numel() * self.v_win.element_size()
            + self.win_valid.numel() * self.win_valid.element_size()
        )
        if self.qkv_conv_state is not None:
            total += self.qkv_conv_state.numel() * self.qkv_conv_state.element_size()
        return total


@dataclass
class AttentionLayerCache:
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    qkv_conv_state: torch.Tensor | None = None

    def ensure_capacity(self, min_len: int) -> None:
        cur_cap = self.k_cache.shape[2]
        if min_len <= cur_cap:
            return
        new_cap = max(int(min_len), max(cur_cap, 1) * 2)
        b, h, _, dh = self.k_cache.shape
        new_k = torch.empty((b, h, new_cap, dh), dtype=self.k_cache.dtype, device=self.k_cache.device)
        new_v = torch.empty((b, h, new_cap, dh), dtype=self.v_cache.dtype, device=self.v_cache.device)
        new_k[:, :, :cur_cap, :].copy_(self.k_cache)
        new_v[:, :, :cur_cap, :].copy_(self.v_cache)
        self.k_cache = new_k
        self.v_cache = new_v

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        if self.qkv_conv_state is not None:
            self.qkv_conv_state.zero_()

    def select_rows(self, idx: torch.Tensor) -> None:
        self.k_cache = self.k_cache[idx].contiguous()
        self.v_cache = self.v_cache[idx].contiguous()
        if self.qkv_conv_state is not None:
            self.qkv_conv_state = self.qkv_conv_state[idx].contiguous()

    def memory_bytes(self) -> int:
        total = (
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )
        if self.qkv_conv_state is not None:
            total += self.qkv_conv_state.numel() * self.qkv_conv_state.element_size()
        return total


LayerCache = ConvLayerCache | FieldLayerCache | SWALayerCache | AttentionLayerCache


class HybridInferenceCache:
    """Per-layer inference state cache for Alloy hybrid models (C + S + R + A)."""

    def __init__(
        self,
        *,
        batch_size: int,
        max_cache_len: int,
        dtype: torch.dtype,
        device: torch.device,
        layers: dict[int, LayerCache],
    ):
        self.batch_size = int(batch_size)
        self.max_cache_len = int(max_cache_len)
        self.dtype = dtype
        self.device = torch.device(device)
        self.layers = layers
        self.seq_len = 0
        self.row_pos = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.key_valid_mask: torch.Tensor | None = None
        self.prev_was_eod = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)

    @classmethod
    def allocate(
        cls,
        model,
        *,
        batch_size: int = 1,
        max_cache_len: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> 'HybridInferenceCache':
        if batch_size < 1:
            raise ValueError(f'batch_size must be >= 1, got {batch_size}')
        if device is None:
            dev = next(model.parameters()).device
        else:
            dev = torch.device(device)
        if dtype is None:
            dtype = torch.bfloat16 if dev.type == 'cuda' else torch.float32
        cap = int(model.max_len if max_cache_len is None else max_cache_len)
        if cap < 1:
            raise ValueError(f'max_cache_len must be >= 1, got {cap}')

        layers: dict[int, LayerCache] = {}
        field_set = set(model.field_indices)
        swa_set = set(model.swa_indices)
        attn_set = set(model.attention_indices)

        for idx in range(model.layers):
            mixer = model.mixers[idx]
            if idx in field_set:
                mc = mixer.heads * mixer.cells
                layers[idx] = FieldLayerCache(
                    field_state=torch.zeros((batch_size, mixer.heads, mixer.cells, mixer.dh), dtype=torch.float32, device=dev),
                    k_conv_state=torch.zeros((batch_size, 3, mc), dtype=dtype, device=dev),
                    q_conv_state=torch.zeros((batch_size, 3, mc), dtype=dtype, device=dev),
                )
            elif idx in swa_set:
                win_len = mixer.window - 1
                qkv_cs = (
                    torch.zeros((batch_size, 3, 3 * mixer.dim), dtype=dtype, device=dev)
                    if getattr(mixer, 'use_qkv_conv', False) else None
                )
                layers[idx] = SWALayerCache(
                    k_win=torch.zeros((batch_size, mixer.heads, win_len, mixer.dh), dtype=dtype, device=dev),
                    v_win=torch.zeros((batch_size, mixer.heads, win_len, mixer.dh), dtype=dtype, device=dev),
                    win_valid=torch.zeros((batch_size, win_len), dtype=torch.bool, device=dev),
                    qkv_conv_state=qkv_cs,
                )
            elif idx in attn_set:
                qkv_cs = (
                    torch.zeros((batch_size, 3, 3 * mixer.dim), dtype=dtype, device=dev)
                    if getattr(mixer, 'use_qkv_conv', False) else None
                )
                layers[idx] = AttentionLayerCache(
                    k_cache=torch.empty((batch_size, mixer.heads, cap, mixer.dh), dtype=dtype, device=dev),
                    v_cache=torch.empty((batch_size, mixer.heads, cap, mixer.dh), dtype=dtype, device=dev),
                    qkv_conv_state=qkv_cs,
                )
            else:
                layers[idx] = ConvLayerCache(
                    conv_state=torch.zeros((batch_size, 3, mixer.inner_dim), dtype=dtype, device=dev),
                )

        return cls(
            batch_size=batch_size,
            max_cache_len=cap,
            dtype=dtype,
            device=dev,
            layers=layers,
        )

    def reset(self) -> None:
        for lc in self.layers.values():
            lc.reset()
        self.seq_len = 0
        self.row_pos.zero_()
        self.key_valid_mask = None
        self.prev_was_eod.zero_()

    def ensure_key_valid_capacity(self, min_len: int) -> None:
        if self.key_valid_mask is None:
            cap = max(int(min_len), self.max_cache_len)
            m = torch.zeros((self.batch_size, cap), dtype=torch.bool, device=self.device)
            if self.seq_len > 0:
                m[:, : self.seq_len] = True
            self.key_valid_mask = m
            self.max_cache_len = cap
            return
        cur_cap = self.key_valid_mask.shape[1]
        if min_len <= cur_cap:
            return
        new_cap = max(int(min_len), max(cur_cap, 1) * 2)
        new_m = torch.zeros((self.batch_size, new_cap), dtype=torch.bool, device=self.device)
        new_m[:, :cur_cap].copy_(self.key_valid_mask)
        self.key_valid_mask = new_m
        self.max_cache_len = new_cap

    def select_rows(self, indices: Sequence[int] | torch.Tensor) -> None:
        if isinstance(indices, torch.Tensor):
            idx_t = indices.to(device=self.device, dtype=torch.long)
        else:
            idx_t = torch.tensor(list(indices), dtype=torch.long, device=self.device)
        if idx_t.ndim != 1 or idx_t.numel() < 1:
            raise ValueError('select_rows requires a non-empty 1D index sequence')
        for lc in self.layers.values():
            lc.select_rows(idx_t)
        self.row_pos = self.row_pos[idx_t].contiguous()
        if self.key_valid_mask is not None:
            self.key_valid_mask = self.key_valid_mask[idx_t].contiguous()
        self.prev_was_eod = self.prev_was_eod[idx_t].contiguous()
        self.batch_size = int(idx_t.numel())

    def memory_bytes(self) -> int:
        total = sum(lc.memory_bytes() for lc in self.layers.values())
        total += self.row_pos.numel() * self.row_pos.element_size()
        if self.key_valid_mask is not None:
            total += self.key_valid_mask.numel() * self.key_valid_mask.element_size()
        return total


def _sample_next_token(
    logits_2d: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample [B] token IDs from [B, V] logits."""
    if temperature <= 0.0:
        return logits_2d.argmax(dim=-1)
    scaled = logits_2d.float() / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        kth = torch.topk(scaled, top_k, dim=-1).values[:, -1:]
        scaled = scaled.masked_fill(scaled < kth, float('-inf'))
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = (cdf - sorted_probs) > float(top_p)
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        choice = torch.multinomial(sorted_probs, 1, generator=generator)
        return sorted_idx.gather(-1, choice).squeeze(-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def _format_stop_reason(tok_id: int) -> str:
    if tok_id == 4:
        return 'eod'
    return f'special_{tok_id}'


def _apply_stop_strings(text: str, stop_strings: tuple[str, ...] | list[str]) -> tuple[str, str | None]:
    earliest_pos = None
    earliest_str = None
    for ss in stop_strings:
        if not ss:
            continue
        pos = text.find(ss)
        if pos != -1 and (earliest_pos is None or pos < earliest_pos):
            earliest_pos = pos
            earliest_str = ss
    if earliest_pos is not None:
        return text[:earliest_pos], f'stop_str:{earliest_str}'
    return text, None


def generate(
    model,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
    stop_token_ids: tuple[int, ...] | set[int] = (4, 9, 0),
    stop_strings: tuple[str, ...] = (),
    tokenizer=None,
    generator: torch.Generator | None = None,
    amp_bf16: bool | None = None,
    cache: HybridInferenceCache | None = None,
    max_context: int | None = None,
) -> dict:
    """Single-stream cached autoregressive generation (supports fresh or continued multi-turn cache)."""
    p_ids = list(int(t) for t in prompt_ids)
    if cache is None and not p_ids:
        raise ValueError('prompt_ids must be non-empty when cache is None')
    device = next(model.parameters()).device
    if amp_bf16 is None:
        amp_bf16 = device.type == 'cuda'
    if max_context is not None and cache is None:
        keep_len = max(1, int(max_context) - (1 if max_new_tokens > 0 else 0))
        if len(p_ids) > keep_len:
            p_ids = p_ids[-keep_len:]

    if cache is None:
        alloc_len = max(1, len(p_ids) + max(0, int(max_new_tokens)))
        cache_dtype = torch.bfloat16 if (device.type == 'cuda' and amp_bf16) else torch.float32
        cache = HybridInferenceCache.allocate(
            model, batch_size=1, max_cache_len=alloc_len, dtype=cache_dtype, device=device,
        )
    elif cache.batch_size != 1:
        raise ValueError(f'generate requires batch_size=1 cache, got {cache.batch_size}')

    max_allow = int(max_new_tokens)
    if max_context is not None:
        max_allow = min(max_allow, max(0, int(max_context) - cache.seq_len - len(p_ids)))

    stop_set = set(int(s) for s in stop_token_ids)
    out_ids: list[int] = []
    stop_reason = 'empty_budget' if max_allow <= 0 else 'max_tokens'

    was_train = model.training
    model.eval()
    try:
        with torch.inference_mode():
            def _step(inp: torch.Tensor) -> torch.Tensor:
                if device.type == 'cuda' and amp_bf16:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        return model(inp, cache=cache, last_only=True)[:, -1, :].float()
                return model(inp, cache=cache, last_only=True)[:, -1, :].float()

            if p_ids:
                logits = _step(torch.tensor([p_ids], dtype=torch.long, device=device))
            elif max_allow > 0:
                raise ValueError('prompt_ids cannot be empty on step 0')

            for step_i in range(max_allow):
                nxt = int(_sample_next_token(
                    logits, temperature=temperature, top_p=top_p, top_k=top_k, generator=generator,
                ).item())
                if nxt in stop_set:
                    stop_reason = _format_stop_reason(nxt)
                    break
                out_ids.append(nxt)
                stopped_by_str = False
                if stop_strings and tokenizer is not None:
                    txt_so_far = tokenizer.decode(out_ids, skip_special_tokens=False)
                    _, ss_reason = _apply_stop_strings(txt_so_far, stop_strings)
                    if ss_reason is not None:
                        stop_reason = ss_reason
                        stopped_by_str = True
                logits = _step(torch.tensor([[nxt]], dtype=torch.long, device=device))
                if stopped_by_str:
                    break
    finally:
        model.train(was_train)

    text = tokenizer.decode(out_ids, skip_special_tokens=False) if tokenizer is not None else ''
    if stop_strings and text:
        text, _ = _apply_stop_strings(text, stop_strings)
    return dict(
        text=text,
        out_ids=out_ids,
        stop_reason=stop_reason,
        prefill_tokens=len(p_ids),
        generated_tokens=len(out_ids),
        cache=cache,
    )
