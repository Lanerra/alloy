"""Full-attention routing and cache regression tests."""
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F


@unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
class FullAttentionTest(unittest.TestCase):
    def setUp(self):
        from portable.configuration_alloy import AlloyConfig
        from portable.modeling_alloy import AlloyForCausalLM
        torch.manual_seed(3901)
        self.model = AlloyForCausalLM(AlloyConfig(
            vocab_size=97, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=96, field_layers=(),
            attention_layers=(0, 1), max_position_embeddings=1024, v1_resid=True,
        ))
        self.ids = torch.randint(10, 95, (2, 35))

    def test_all_valid_loss_and_gradients(self):
        def evaluate(mask):
            self.model.zero_grad(set_to_none=True)
            out = self.model(self.ids, attention_mask=mask, labels=self.ids, use_cache=False)
            out.loss.backward()
            return [out.logits.detach(), out.loss.detach()] + [
                p.grad.detach() for p in self.model.parameters() if p.grad is not None
            ]

        ref = evaluate(None)
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            result = evaluate(torch.ones_like(self.ids))
        self.assertEqual(sdpa.call_count, 2)
        for call in sdpa.call_args_list:
            self.assertTrue(call.kwargs["is_causal"])
            self.assertIsNone(call.kwargs.get("attn_mask"))
        for x, y in zip(ref, result, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    @torch.no_grad()
    def test_padded_history_without_new_mask(self):
        mask = torch.ones_like(self.ids)
        mask[0, :6] = 0
        ref = self.model(self.ids, attention_mask=mask, use_cache=False).logits
        state = self.model(self.ids[:, :19], attention_mask=mask[:, :19], use_cache=True)
        for start, end in ((19, 20), (20, 35)):
            state = self.model(self.ids[:, start:end], past_key_values=state.past_key_values, use_cache=True)
            torch.testing.assert_close(state.logits, ref[:, start:end], atol=1e-4, rtol=1e-4)

    @torch.no_grad()
    def test_variable_prefill_and_offset_chunks(self):
        ids = torch.randint(10, 95, (2, 319))
        valid = torch.ones_like(ids)
        valid[0, :17] = 0
        valid[1, :3] = 0
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            ref = self.model(ids, attention_mask=valid, use_cache=False).logits
        self.assertEqual([call.args[0].size(2) for call in sdpa.call_args_list], [302, 316] * 2)
        self.assertTrue(all(c.kwargs["is_causal"] for c in sdpa.call_args_list))
        state = self.model(ids[:, :31], attention_mask=valid[:, :31], use_cache=True)
        state = self.model(ids[:, 31:], past_key_values=state.past_key_values, use_cache=True)
        torch.testing.assert_close(state.logits, ref[:, 31:], atol=1e-4, rtol=1e-4)

    def test_portable_tiles_match_dense(self):
        from portable.modeling_alloy import _full_attention
        for offset in (0, 11):
            valid = torch.rand(2, 263 + offset) > .25
            valid[0] = False
            compare_dense(self, _full_attention, offset=offset, valid=valid)


def compare_dense(case, fn, *, offset=0, valid=None, doc=None, native=False):
    t = 263
    klen = t + offset
    q, k, v = inputs = tuple(torch.randn(2, 2, n, 8, dtype=torch.float64, requires_grad=True)
                             for n in (t, klen, klen))
    row = torch.arange(offset, klen)[:, None]
    key = torch.arange(klen)
    mask = key <= row
    if doc is not None:
        mask = mask & (doc[:, None, :, None] == doc[:, None, None, :])
    if valid is not None:
        mask = mask & valid[:, None, None]
        if native:
            mask = mask | (~mask.any(-1, keepdim=True) & (key == row))
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    weight = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, inputs, weight)
    masks, saved = [], []
    sdpa = F.scaled_dot_product_attention

    def observe(*args, **kwargs):
        m = kwargs.get("attn_mask")
        if m is not None:
            masks.append(m.shape)
        return sdpa(*args, **kwargs)

    def track(tensor):
        saved.append(tensor.shape)
        return tensor.detach()

    with patch.object(F, "scaled_dot_product_attention", observe):
        with torch.autograd.graph.saved_tensors_hooks(track, lambda x: x):
            out = fn(q, k, v, valid)
        gradients = torch.autograd.grad(out, inputs, weight)
    case.assertTrue(all(shape[-2] <= 128 for shape in masks))
    # CPU SDPA may save per-row log normalizers of shape (B, H, Q).
    case.assertFalse(any(len(shape) >= 2 and min(shape[-2:]) > 8 for shape in saved), saved)
    torch.testing.assert_close(ref, out, rtol=1e-10, atol=1e-10)
    for a, b in zip(expected, gradients, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


class NativeAttentionTest(unittest.TestCase):
    def test_cached_prefix(self):
        from alloy._native.global_attention import bounded_attention
        torch.manual_seed(3901)
        for valid in (None, torch.arange(300)[None] >= torch.tensor([[41], [293]])):
            compare_dense(self, lambda q, k, v, m: bounded_attention(q, k, v, valid=m),
                          offset=37, valid=valid, native=True)

    def test_packed_and_repeated_ids(self):
        from alloy._native.global_attention import packed_attention, segmented_attention
        torch.manual_seed(3901)
        for repeat in (False, True):
            doc = torch.arange(263)[None] // torch.tensor([[79], [131]])
            if repeat:
                doc[0, -5:] = 0
            plan = packed_attention(doc)
            self.assertEqual(plan.ends is None, repeat)
            compare_dense(self, lambda q, k, v, _: segmented_attention(q, k, v, plan), doc=doc)
