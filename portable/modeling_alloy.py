"""Portable PyTorch inference for Alloy. Cache entries are local to one sequence batch."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_alloy import AlloyConfig

SWA_HISTORY = 31  # 32 positions including the query itself.


def causal_conv(x, taps, bias, history, valid):
    """Four depthwise taps, most recent first. Cache the last three inputs."""
    x = x.masked_fill(~valid[..., None], 0)
    p = F.pad(x, (0, 0, 3, 0)) if history is None else torch.cat((history, x), dim=1)
    w = taps.to(x.dtype)
    y = (p[:, 3:] * w[0] + p[:, 2:-1] * w[1] + p[:, 1:-2] * w[2]
         + p[:, :-3] * w[3] + bias.to(x.dtype))
    return y, p[:, -3:].clone()


class ShortConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, n = config.hidden_size, config.conv_size
        self.in_proj = nn.Linear(d, n * 2, bias=False)
        self.conv_w = nn.Parameter(torch.zeros(n, 4))
        self.conv_b = nn.Parameter(torch.zeros(n))
        self.out_proj = nn.Linear(n, d)

    def forward(self, x, past, valid, rope, mask):
        u, gate = self.in_proj(x).chunk(2, -1)
        y, hist = causal_conv(u, self.conv_w.T.flip(0), self.conv_b, past[0] if past else None, valid)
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

    def forward(self, x, past, valid, rope, mask):
        b, t, d = x.shape
        h = self.heads
        kh, qh, state = past or (None, None, None)
        k, kh = causal_conv(self.k_proj(x), self.k_conv_w, self.k_conv_b, kh, valid)
        q, qh = causal_conv(self.q_proj(x), self.q_conv_w, self.q_conv_b, qh, valid)
        k = F.normalize(k.float().view(b, t, h, -1).transpose(1, 2), dim=-1, eps=1e-6).contiguous()
        q = F.normalize(q.float().view(b, t, h, -1).transpose(1, 2), dim=-1, eps=1e-6).contiguous()
        v = self.value(x).view(b, t, h, -1).transpose(1, 2).float().contiguous()
        with torch.autocast(x.device.type, enabled=False):
            w = torch.cat((self.write_gate.weight, self.decay_gate.weight)).float()
            bias = torch.cat((self.write_gate.bias, self.decay_gate.bias)).float()
            gate, decay = F.linear(x.float(), w, bias).sigmoid().transpose(1, 2).chunk(2, 1)
        gate = gate.masked_fill(~valid[:, None], 0)
        decay = decay.masked_fill(~valid[:, None], 1)
        norm = k.square().sum(-1)
        eps = torch.finfo(k.dtype).tiny
        scale = torch.where(norm >= eps, gate / norm.clamp_min(eps), 0.0)
        write = scale[..., None] * k
        if state is None:
            state = k.new_zeros(b, h, self.cells, d // h)
        reads = []
        for i in range(t):
            # Read before decay. The write corrects the decayed prediction at the key.
            reads.append((q[:, :, i, :, None] * state).sum(-2))
            state = decay[:, :, i, None, None] * state
            error = v[:, :, i] - (k[:, :, i, :, None] * state).sum(-2)
            state = state + write[:, :, i, :, None] * error[:, :, None, :]
        y = torch.stack(reads, 1).reshape(b, t, d)
        return self.out(y.to(x.dtype)), (kh, qh, state)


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

    def forward(self, x, past, valid, rope, mask, v1):
        b, t, d = x.shape
        y, hist = causal_conv(self.qkv(x), self.qkv_conv_w, self.qkv_conv_b,
                              past[0] if past else None, valid)
        q, k, v = y.view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        # Share only the current tokens' values. Cached values already include the gate.
        current_values = v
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
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.out(y.transpose(1, 2).reshape(b, t, d)), (hist, k, v), current_values


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, n = config.hidden_size, config.intermediate_size
        self.gate_up = nn.Linear(d, n * 2, bias=False)
        self.down = nn.Linear(n, d, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(gate) * up)


class AlloyForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = AlloyConfig
    _is_stateful = True
    _tied_weights_keys = ["lm_head.weight"]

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

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, return_dict=None, labels=None,
                logits_to_keep=0, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Pass input_ids or inputs_embeds.")
        x = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        b, t, d = x.shape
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
        else:
            if attention_mask.shape != (b, total):
                raise ValueError("Supply a 2D padding mask covering the full prefix.")
            full = attention_mask.bool()
            valid = full[:, -t:]
        mask = None
        if self.config.attention_layers and (past or attention_mask is not None):
            index = torch.arange(total, device=x.device)
            mask = full[:, None, None, :] & (index[-t:, None] >= index)
        sliding_mask = None
        if self.config.swa_layers:
            # Keys cover the retained prefix plus all tokens in the current call.
            prefix = min(start, SWA_HISTORY)
            width = prefix + t
            band = torch.ones((t, width), dtype=torch.bool, device=x.device)
            band.tril_(prefix).triu_(prefix - SWA_HISTORY)
            sliding_mask = full[:, None, None, -width:] & band
        head_dim = d // self.config.num_attention_heads
        freq = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
        inv = 1.0 / (self.config.rope_theta ** (freq / head_dim))
        pos = (full.long().cumsum(1)[:, -t:] - 1).clamp_min(0)
        angle = (pos[:, None, :, None].float() * inv).repeat(1, 1, 1, 2)
        rope = angle.cos(), angle.sin()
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
                    hist, k, v = history
                    history = hist, k[:, :, -SWA_HISTORY:], v[:, :, -SWA_HISTORY:]
                attn_mask = sliding_mask if sliding else mask
                y, state, values = mixer(hidden, history, valid, rope, attn_mask, v1)
                if sliding and use_cache:
                    # Clone after attention so slices cannot pin prefill/QKV storage.
                    hist, k, v = state
                    state = hist, k[:, :, -SWA_HISTORY:].clone(), v[:, :, -SWA_HISTORY:].clone()
                if i == self.value_source:
                    v1 = values
            else:
                y, state = mixer(hidden, history, valid, rope, mask)
            if use_cache:
                cache.append(state)
            x = x + self.post_norms1[i](y)
            x = x + self.post_norms2[i](self.ffns[i](self.norms2[i](x)))
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(self.final_norm(x)[:, keep])
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].reshape(-1))
        output = CausalLMOutputWithPast(loss=loss, logits=logits,
                                       past_key_values=tuple(cache) if use_cache else None)
        return output.to_tuple() if return_dict is False else output
