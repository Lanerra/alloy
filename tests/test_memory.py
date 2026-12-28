"""Regression checks for standalone loss and portable decoding memory."""

import importlib.util
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch
from alloy.config import ROOT, VOCAB, Config
from train import objective


class MemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = replace(
            Config.read(ROOT / "configs/67m.json"), layout="SA", dim=64, heads=2,
            ff=128, max_len=128,
        )

    def test_chunked_loss(self):
        tokens = torch.arange(24).view(2, 12)
        data = SimpleNamespace(batch=lambda *_: (tokens[:, :-1], tokens[:, 1:]))
        args = SimpleNamespace(batch_size=2, device="cpu", precision="fp32")
        for tied in (True, False):
            with self.subTest(tied=tied):
                model = replace(self.cfg, tie_embeddings=tied).build()
                args.ce_chunk_rows = 0
                ref = objective(model, data, None, args)
                (ref / 3).backward()
                grads = {name: p.grad for name, p in model.named_parameters()}
                model.zero_grad(set_to_none=True)

                args.ce_chunk_rows = 7  # Cross batch boundaries and leave a one-row tail.
                rows, saved = [], []

                def track(module, inputs, output):
                    rows.append(output.numel() // VOCAB)

                def pack(t):
                    if t.ndim == 2 and t.size(1) == VOCAB:
                        saved.append(t.shape)
                    return t

                model.lm_head.register_forward_hook(track)
                with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                    loss = objective(model, data, None, args)
                self.assertEqual(rows, [7, 7, 7, 1])
                self.assertEqual(saved, [])
                torch.testing.assert_close(loss, ref, rtol=1e-4, atol=1e-6)
                (loss / 3).backward()
                for name, p in model.named_parameters():
                    torch.testing.assert_close(p.grad, grads[name], rtol=1e-4, atol=1e-6, msg=name)
                rows.clear()
                with torch.no_grad():
                    val = objective(model, data, None, args)
                self.assertEqual(rows, [7, 7, 7, 1])
                torch.testing.assert_close(val, ref, rtol=1e-4, atol=1e-6)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
    @torch.no_grad()
    def test_portable_window(self):
        from portable.configuration_alloy import AlloyConfig
        from portable.modeling_alloy import AlloyForCausalLM

        native = self.cfg.build().eval()
        model = AlloyForCausalLM(AlloyConfig(**self.cfg.hf_config())).eval()
        model.load_state_dict(native.state_dict())
        ids = torch.randint(VOCAB, (2, 85))
        for padded in (False, True):
            mask = None
            if padded:
                mask = torch.ones_like(ids)
                mask[0, :9] = 0
            expected = model(ids, attention_mask=mask, use_cache=False).logits
            if not padded:
                torch.testing.assert_close(expected, native(ids), atol=1e-4, rtol=1e-4)
            past, start = None, 0
            for end in (31, 32, 33, 70, 84, 85):
                result = model(
                    ids[:, start:end], attention_mask=None if mask is None else mask[:, :end],
                    past_key_values=past, use_cache=True,
                )
                torch.testing.assert_close(
                    result.logits, expected[:, start:end], atol=1e-4, rtol=1e-4
                )
                past = result.past_key_values
                self.assertEqual(past[0][0].size(-1), end)
                for tensor in past[1][1:]:
                    self.assertEqual(tensor.size(2), min(end, 31))
                    self.assertEqual(tensor.untyped_storage().nbytes(), tensor.nbytes)
                for tensor in past[2][1:]:
                    self.assertEqual(tensor.size(2), end)
                start = end
