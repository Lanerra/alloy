"""Portable PyTorch inference for Alloy. Cache entries are local to one sequence batch."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_alloy import AlloyConfig

SWA_HISTORY = 31  # 32 positions including the query itself.


def sliding_blocks(full, start, t, *, padded):
    """Share a bounded 32-token causal band across sliding layers."""
    block = min(256, t)
    prefix = min(start, SWA_HISTORY)
    # After the first block every query block has exactly 31 preceding keys.
    history = SWA_HISTORY if t > block else prefix
    band = torch.ones((block, block + history), dtype=torch.bool, device=full.device)
    band.tril_(history).triu_(history - SWA_HISTORY)
    blocks = []
    for lo in range(0, t, block):
        hi = min(t, lo + block)
        left = max(0, prefix + lo - SWA_HISTORY)
        right = prefix + hi
        offset = history - (prefix + lo - left)
        mask = band[None, None, :hi - lo, offset:offset + right - left]
        if padded:
            mask = mask & full[:, None, None, start - prefix + left:start + hi]
        blocks.append((slice(lo, hi), slice(left, right), mask))
    return blocks


def causal_conv(x, taps, bias, history, valid, use_cache):
    """Four depthwise taps, most recent first. Cache the last three inputs."""
    if valid is not None:
        x = x.masked_fill(~valid[..., None], 0)
    p = F.pad(x, (0, 0, 3, 0)) if history is None else torch.cat((history, x), dim=1)
    w = taps.to(x.dtype)
    y = (p[:, 3:] * w[0] + p[:, 2:-1] * w[1] + p[:, 1:-2] * w[2]
         + p[:, :-3] * w[3] + bias.to(x.dtype))
    return y, p[:, -3:].clone() if use_cache else None


class ShortConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, n = config.hidden_size, config.conv_size
        self.in_proj = nn.Linear(d, n * 2, bias=False)
        self.conv_w = nn.Parameter(torch.zeros(n, 4))
        self.conv_b = nn.Parameter(torch.zeros(n))
        self.out_proj = nn.Linear(n, d)

    def forward(self, x, past, valid, rope, mask, *, use_cache=True):
        u, gate = self.in_proj(x).chunk(2, -1)
        y, hist = causal_conv(u, self.conv_w.T.flip(0), self.conv_b, past[0] if past else None, valid, use_cache)
        return self.out_proj(F.silu(y) * F.silu(gate)), (hist,)


class DeltaField(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, h = config.hidden_size, config.num_attention_heads
        self.heads, self.cells = h, config.field_size
        n = h * self.cells
        self.k_proj = nn.Linear(d, n, bias=False)
        self.q_proj = nn.Linear(d, n, bias=False)
        self.k_conv_w = nn.Parameter(torch.zeros(4, n))
        self.q_conv_w = nn.Parameter(torch.zeros(4, n))
        self.k_conv_b = nn.Parameter(torch.zeros(n))
        self.q_conv_b = nn.Parameter(torch.zeros(n))
        self.write_gate = nn.Linear(d, h)
        self.decay_gate = nn.Linear(d, h)
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x, past, valid, rope, mask, *, use_cache=True):
        b, t, d = x.shape
        h = self.heads
        kh, qh, state = past or (None, None, None)
        k, kh = causal_conv(self.k_proj(x), self.k_conv_w, self.k_conv_b, kh, valid, use_cache)
        q, qh = causal_conv(self.q_proj(x), self.q_conv_w, self.q_conv_b, qh, valid, use_cache)
        k = F.normalize(k.float().view(b, t, h, -1).transpose(1, 2), dim=-1, eps=1e-6).contiguous()
        q = F.normalize(q.float().view(b, t, h, -1).transpose(1, 2), dim=-1, eps=1e-6).contiguous()
        v = self.value(x).view(b, t, h, -1).transpose(1, 2).float().contiguous()
        with torch.autocast(x.device.type, enabled=False):
            w = torch.cat((self.write_gate.weight, self.decay_gate.weight)).float()
            bias = torch.cat((self.write_gate.bias, self.decay_gate.bias)).float()
            gate, decay = F.linear(x.float(), w, bias).sigmoid().transpose(1, 2).chunk(2, 1)
        if valid is not None:
            gate = gate.masked_fill(~valid[:, None], 0)
            decay = decay.masked_fill(~valid[:, None], 1)
        norm = k.square().sum(-1)
        eps = torch.finfo(k.dtype).tiny
        scale = torch.where(norm >= eps, gate / norm.clamp_min(eps), 0.0)
        write = scale[..., None] * k
        if state is None:
            state = k.new_zeros(b, h, self.cells, d // h)
        # Store boundary states instead of a pair of FP32 matrices per token.
        # Recompute only the deterministic recurrence, never the projections.
        inputs = (k, q, v, write, decay)
        if t > 64 and torch.is_grad_enabled() and any(z.requires_grad for z in (*inputs, state)):
            chunks = []
            for block in zip(*(z.split(64, dim=2) for z in inputs)):
                reads, state = checkpoint(self._scan, *block, state, use_reentrant=False,
                                          preserve_rng_state=False)
                chunks.append(reads)
            y = torch.cat(chunks, 1)
        else:
            y, state = self._scan(*inputs, state)
        y = y.reshape(b, t, d)
        return self.out(y.to(x.dtype)), (kh, qh, state)

    @staticmethod
    def _scan(k, q, v, write, decay, state):
        reads = []
        for i in range(k.size(2)):
            # Read before decay. The write corrects the decayed prediction at the key.
            reads.append((q[:, :, i, :, None] * state).sum(-2))
            state = decay[:, :, i, None, None] * state
            error = v[:, :, i] - (k[:, :, i, :, None] * state).sum(-2)
            state = state + write[:, :, i, :, None] * error[:, :, None, :]
        return torch.stack(reads, 1), state


# Bound the query dimension of explicit masks, including during backward.
_QUERY_TILE = 128


def _prefix_tile(q, k, v, valid):
    # Keys were truncated at the last query. Align queries to the right edge.
    end, count = k.size(2), q.size(2)
    keys = torch.arange(end, device=q.device)
    allowed = keys[-count:, None] >= keys
    if valid is not None:
        allowed = allowed & valid[:, None, None, :end]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)


def _full_attention(q, k, v, mask):
    count, total = q.size(2), k.size(2)
    if count == 1:
        valid = None if mask is None else mask[:, None, None, :]
        return F.scaled_dot_product_attention(q, k, v, attn_mask=valid, is_causal=False)
    if mask is None and count == total:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
    if isinstance(mask, tuple):
        # Eager left-padded prefill. Invalid prefix queries have zero output.
        rows = []
        for i, start in enumerate(mask):
            suffix = (slice(i, i + 1), slice(None), slice(start, None))
            result = F.scaled_dot_product_attention(q[suffix], k[suffix], v[suffix], is_causal=True)
            rows.append(F.pad(result, (0, 0, start, 0)))
        return torch.cat(rows, dim=0)

    # Works with dynamic padding, noncontiguous validity and cached chunks.
    # Build the mask *inside* checkpoint to avoid saving every tile for backward.
    backward = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    parts = []
    for lo in range(0, count, _QUERY_TILE):
        hi = min(lo + _QUERY_TILE, count)
        end = total - count + hi
        args = (q[:, :, lo:hi], k[:, :, :end], v[:, :, :end], mask)
        if backward:
            y = checkpoint(_prefix_tile, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            y = _prefix_tile(*args)
        parts.append(y)
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)


class Attention(nn.Module):
    def __init__(self, config, *, sliding=False, inject=False):
        super().__init__()
        d = config.hidden_size
        self.heads = config.num_attention_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.qkv_conv_w = nn.Parameter(torch.zeros(4, 3 * d))
        self.qkv_conv_b = nn.Parameter(torch.zeros(3 * d))
        self.q_norm = nn.Identity() if sliding else nn.RMSNorm(d // self.heads)
        self.k_norm = nn.Identity() if sliding else nn.RMSNorm(d // self.heads)
        self.v1_gate = nn.Linear(d, self.heads) if inject else None
        self.out = nn.Linear(d, d)

    def forward(self, x, past, valid, rope, mask, v1, *, capture=False, use_cache=True):
        b, t, d = x.shape
        y, hist = causal_conv(self.qkv(x), self.qkv_conv_w, self.qkv_conv_b,
                              past[0] if past else None, valid, use_cache)
        q, k, v = y.view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        # Share only the current tokens' values. Cached values already include the gate.
        current_values = v if capture else None
        if self.v1_gate is not None:
            gate = F.relu(self.v1_gate(x)).transpose(1, 2).unsqueeze(-1)
            v = v + gate * v1
        cos, sin = rope

        def rotate(z):
            left, right = z.chunk(2, -1)
            return z * cos.to(z.dtype) + torch.cat((-right, left), -1) * sin.to(z.dtype)

        q, k = rotate(self.q_norm(q)), rotate(self.k_norm(k))
        if past:
            k = torch.cat((past[1], k), dim=2)
            v = torch.cat((past[2], v), dim=2)
        if isinstance(mask, list):
            parts = [F.scaled_dot_product_attention(q[:, :, rows], k[:, :, keys], v[:, :, keys],
                                                    attn_mask=band)
                     for rows, keys, band in mask]
            y = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
            del parts
            if use_cache:
                k = k[:, :, -SWA_HISTORY:].clone()
                v = v[:, :, -SWA_HISTORY:].clone()
        else:
            y = _full_attention(q, k, v, mask)
            if use_cache and not past and self.v1_gate is None:
                # Own V without pinning packed QKV. Decode and injection already
                # allocate separate values. Reuse the compact copy for V1 too.
                v = v.clone(memory_format=torch.contiguous_format)
                if capture:
                    current_values = v
        if capture and (current_values is not v or (not use_cache and not torch.is_grad_enabled())):
            current_values = current_values.clone()
        state = (hist, k, v) if use_cache else None
        return self.out(y.transpose(1, 2).reshape(b, t, d)), state, current_values


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, n = config.hidden_size, config.intermediate_size
        self.gate_up = nn.Linear(d, n * 2, bias=False)
        self.down = nn.Linear(n, d, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(gate) * up)


class _ShiftedLabelCollator:
    """Make pre-shift and post-shift target counts agree for Trainer."""

    def __init__(self, collate):
        self.collate = collate

    def __call__(self, features):
        batch = self.collate(features)
        if batch.get("labels") is None:
            return batch
        # Labels can alias input_ids or be owned by the dataset.
        labels = batch["labels"].clone()
        labels[:, :1] = -100
        return {**batch, "labels": labels}


class AlloyForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = AlloyConfig
    _is_stateful = True
    _tied_weights_keys = ["lm_head.weight"]
    accepts_loss_kwargs = True

    @staticmethod
    def trainer_collator(collate):
        """Wrap the final collator before Trainer counts an accumulation window."""
        return _ShiftedLabelCollator(collate)

    def __init__(self, config):
        super().__init__(config)
        d, n = config.hidden_size, config.num_hidden_layers
        self.embedding = nn.Embedding(config.vocab_size, d)
        self.embed_norm = nn.RMSNorm(d)
        self.resid_lambdas = nn.Parameter(torch.ones(n))
        self.x0_lambdas = nn.Parameter(torch.zeros(n))
        self.mixers = nn.ModuleList()
        sources = config.swa_layers or config.attention_layers
        self.value_source = sources[0] if config.v1_resid else None
        for i in range(n):
            if i in config.swa_layers or i in config.attention_layers:
                inject = config.v1_resid and i in config.attention_layers and i > self.value_source
                mixer = Attention(config, sliding=i in config.swa_layers, inject=inject)
            else:
                mixer = DeltaField(config) if i in config.field_layers else ShortConv(config)
            self.mixers.append(mixer)
        self.ffns = nn.ModuleList(SwiGLU(config) for _ in range(n))
        for name in ("norms1", "norms2", "post_norms1", "post_norms2"):
            setattr(self, name, nn.ModuleList(nn.RMSNorm(d) for _ in range(n)))
        self.final_norm = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedding

    def set_input_embeddings(self, value):
        self.embedding = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        return tuple(tuple(x.index_select(0, beam_idx) for x in layer) for layer in past_key_values)

    def _chunked_loss_sum(self, hidden, targets, rows):
        def project_and_sum(h, y):
            return F.cross_entropy(self.lm_head(self.final_norm(h)).float(), y, reduction="sum")

        states = hidden[:, :-1].reshape(-1, hidden.size(-1))
        labels = targets.reshape(-1)
        if not labels.numel():
            # Keep a gradient path even when only the untied output head is trainable.
            return project_and_sum(states, labels)
        losses = []
        for h, y in zip(states.split(rows), labels.split(rows)):
            if torch.is_grad_enabled() and labels.numel() > rows:
                value = checkpoint(project_and_sum, h, y, use_reentrant=False,
                                   preserve_rng_state=False)
            else:
                value = project_and_sum(h, y)
            losses.append(value)
        return torch.stack(losses).sum()

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, return_dict=None, labels=None,
                logits_to_keep=0, loss_only=False, ce_chunk_rows=1024, num_items_in_batch=None, **kwargs):
        """Loss covers all valid shifted labels regardless of logit selection.

        num_items_in_batch counts valid shifted targets across the entire
        accumulation window. Without it, return this forward's token mean.
        """
        if labels is not None and (type(ce_chunk_rows) is not int or ce_chunk_rows < 1):
            raise ValueError("ce_chunk_rows must be a positive integer.")
        if loss_only:
            if labels is None or not isinstance(logits_to_keep, int) or logits_to_keep != 0:
                raise ValueError("loss_only=True requires labels and no logit selection.")
            if use_cache is None:
                use_cache = False
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Pass input_ids or inputs_embeds.")
        x = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        b, t, d = x.shape
        if labels is not None and labels.shape != (b, t):
            raise ValueError("Supply labels matching the batch and sequence dimensions.")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        # Entry zero stores the prefix mask. Subsequent entries follow layer order.
        past = past_key_values
        start = past[0][0].size(-1) if past else 0
        total = start + t
        if t < 1 or total > self.config.max_position_embeddings:
            raise ValueError("Sequence length outside the Alloy context window.")
        if attention_mask is None:
            valid = torch.ones((b, t), device=x.device, dtype=torch.bool)
            full = torch.cat((past[0][0][:, 0], valid), 1) if past else valid
            valid = None  # All new tokens are valid. Avoid per-layer masked copies.
        else:
            if attention_mask.shape != (b, total):
                raise ValueError("Supply a 2D padding mask covering the full prefix.")
            full = attention_mask.bool()
            valid = full[:, -t:]
        # One host read per explicitly masked eager prefill, never per layer
        # or decode token. Graphs take the shape-static tiled path instead.
        all_valid = not past and attention_mask is None
        mask = None if all_valid else full
        if (not past and t > 1 and attention_mask is not None
                and not torch.compiler.is_compiling()
                and (not x.is_cuda or not torch.cuda.is_current_stream_capturing())):
            # A row containing valid -> invalid has holes or right padding.
            irregular = (full[:, :-1] & ~full[:, 1:]).any(dim=1)
            starts = tuple((~full).sum(dim=1).masked_fill(irregular, -1).tolist())
            all_valid = all(start == 0 for start in starts)
            if all_valid:
                valid = mask = None
            elif all(0 <= start < t for start in starts):
                mask = starts
        sliding_mask = None
        if self.config.swa_layers:
            sliding_mask = sliding_blocks(full, start, t, padded=not all_valid)
        head_dim = d // self.config.num_attention_heads
        freq = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
        inv = 1.0 / (self.config.rope_theta ** (freq / head_dim))
        if t == 1:
            pos = full.sum(1, keepdim=True).sub_(1).clamp_min_(0)
        elif all_valid:
            pos = torch.arange(t, device=x.device)[None]
        else:
            pos = (full.cumsum(1)[:, -t:] - 1).clamp_min_(0)
        angle = (pos[:, None, :, None].float() * inv).repeat(1, 1, 1, 2)
        rope = angle.cos(), angle.sin()
        del angle
        cache = [(full[:, None],)]
        v1 = None
        x0 = x = self.embed_norm(x)
        for i, mixer in enumerate(self.mixers):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            hidden = self.norms1[i](x)
            history = past[i + 1] if past else None
            if isinstance(mixer, Attention):
                sliding = i in self.config.swa_layers
                if sliding and history and history[1].size(2) > SWA_HISTORY:
                    # Also accept unbounded caches from earlier exports.
                    history = (history[0], history[1][:, :, -SWA_HISTORY:],
                               history[2][:, :, -SWA_HISTORY:])
                attn_mask = sliding_mask if sliding else mask
                y, state, values = mixer(hidden, history, valid, rope, attn_mask, v1,
                                         capture=i == self.value_source, use_cache=use_cache)
                if i == self.value_source:
                    v1 = values
                del values
            else:
                y, state = mixer(hidden, history, valid, rope, mask, use_cache=use_cache)
            del hidden
            if use_cache:
                cache.append(state)
            x = x + self.post_norms1[i](y)
            del y, state
            x = x + self.post_norms2[i](self.ffns[i](self.norms2[i](x)))
        logits = loss = None
        if not loss_only:
            keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(self.final_norm(x[:, keep]))
        if labels is not None:
            targets = labels[:, 1:].to(x.device)
            # Only a full, ordered projection can be reused for next-token loss.
            if not loss_only and isinstance(logits_to_keep, int) and (
                logits_to_keep == 0 or logits_to_keep >= t
            ):
                total_loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1),
                                             targets.reshape(-1), reduction="sum")
            else:
                total_loss = self._chunked_loss_sum(x, targets, ce_chunk_rows)
            if num_items_in_batch is None:
                count = targets.ne(-100).sum()
            else:
                # Trainer owns any cross-device reduction and DDP compensation.
                count = torch.as_tensor(num_items_in_batch, device=total_loss.device)
                if count.numel() != 1:
                    raise ValueError("num_items_in_batch must be a single shifted target count.")
                count = count.reshape(())
            loss = total_loss / count.clamp_min(1)
        output = CausalLMOutputWithPast(loss=loss, logits=logits,
                                       past_key_values=tuple(cache) if use_cache else None)
        return output.to_tuple() if return_dict is False else output
