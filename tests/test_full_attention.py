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
