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

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
    @torch.no_grad()
    def test_full_attention_owns_values(self):
        from portable.configuration_alloy import AlloyConfig
        from portable.modeling_alloy import AlloyForCausalLM

        for inject in (False, True):
            cfg = replace(self.cfg, layout="AA", v1_resid=inject)
            model = AlloyForCausalLM(AlloyConfig(**cfg.hf_config())).eval()
            model.load_state_dict(cfg.build().state_dict())
            ids = torch.arange(70).view(2, 35)
            prefix = model(ids[:, :33], use_cache=True, logits_to_keep=1)
            for layer in prefix.past_key_values[1:]:
                for x in layer[1:]:
                    self.assertEqual(x.untyped_storage().nbytes(), x.nbytes)
            tail = model(ids[:, 33:], past_key_values=prefix.past_key_values, use_cache=False)
            expected = model(ids, use_cache=False).logits[:, -3:]
            actual = torch.cat((prefix.logits, tail.logits), dim=1)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
    def test_sliding_blocks_match_dense_band(self):
        from portable.modeling_alloy import sliding_blocks

        for start, t in ((0, 8192), (8, 257), (31, 529), (95, 1), (512, 310)):
            full = torch.ones(2, start + t, dtype=torch.bool)
            full[0, :17] = False
            blocks = sliding_blocks(full, start, t, padded=True)
            self.assertEqual(sum(rows.stop - rows.start for rows, _, _ in blocks), t)
            for rows, keys, band in blocks:
                self.assertLessEqual(band.size(-2), 256)
                self.assertLessEqual(band.size(-1), 287)
                q = start + torch.arange(rows.start, rows.stop)
                k = start - min(31, start) + torch.arange(keys.start, keys.stop)
                self.assertEqual(k[0], max(0, start + rows.start - 31))
                self.assertEqual(k[-1], q[-1])
                diff = q[:, None] - k
                want = full[:, None, None, k] & (diff >= 0) & (diff < 32)
                self.assertTrue(torch.equal(band, want))

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
    def test_portable_loss_and_field_boundaries(self):
        from portable.configuration_alloy import AlloyConfig
        from portable.modeling_alloy import AlloyForCausalLM
        from unittest.mock import patch

        cfg = replace(self.cfg, layout="RA", v1_resid=False, max_len=256)
        model = AlloyForCausalLM(AlloyConfig(**cfg.hf_config()))
        model.load_state_dict(cfg.build().state_dict())
        ids = torch.arange(262).view(2, 131)
        labels = ids.clone()
        labels[:, :70] = -100
        with patch("portable.modeling_alloy.checkpoint", lambda fn, *args, **kw: fn(*args)):
            ref = model(ids, labels=labels, use_cache=False).loss
            ref.backward()
        grads = {n: p.grad for n, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        matrices, rows = [], []

        def pack(x):
            if x.shape == (2, 2, 32, 32):
                matrices.append(x.shape)
            return x

        model.lm_head.register_forward_hook(lambda _, args, out: rows.append(out.size(0)))
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            out = model(ids, labels=labels, loss_only=True, ce_chunk_rows=67)
        self.assertIsNone(out.logits)
        self.assertIsNone(out.past_key_values)
        self.assertEqual(rows, [67, 67, 67, 59])
        self.assertEqual(len(matrices), 3)
        torch.testing.assert_close(out.loss, ref, rtol=1e-4, atol=1e-5)
        out.loss.backward()
        for n, p in model.named_parameters():
            torch.testing.assert_close(p.grad, grads[n], rtol=1e-4, atol=1e-5, msg=n)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
    def test_selected_logits_keep_full_loss(self):
        from portable.configuration_alloy import AlloyConfig
        from portable.modeling_alloy import AlloyForCausalLM

        model = AlloyForCausalLM(AlloyConfig(**self.cfg.hf_config())).train()
        model.load_state_dict(self.cfg.build().state_dict())
        ids = torch.arange(24).view(2, 12)
        labels = ids.clone()
        labels[0, :8] = -100
        labels[1, -3:] = -100
        full = model(ids, labels=labels)
        self.assertIsNotNone(full.past_key_values)
        ref = torch.nn.functional.cross_entropy(
            full.logits[:, :-1].flatten(0, 1), labels[:, 1:].reshape(-1)
        )
        torch.testing.assert_close(full.loss, ref)
        ref.backward()
        grad = model.embedding.weight.grad.clone()
        for selection in (1, torch.tensor([7, 2, 3]), torch.arange(11, -1, -1)):
            with self.subTest(selection=selection):
                model.zero_grad(set_to_none=True)
                out = model(ids, labels=labels, logits_to_keep=selection, ce_chunk_rows=5)
                want = full.logits[:, -1:] if isinstance(selection, int) else full.logits[:, selection]
                torch.testing.assert_close(out.logits, want, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(out.loss, ref)
                out.loss.backward()
                torch.testing.assert_close(model.embedding.weight.grad, grad, rtol=1e-4, atol=1e-5)
        with self.assertRaises(ValueError):
            model(ids, labels=labels[:, :-1])
        with self.assertRaises(ValueError):
            model(ids, labels=labels, loss_only=True, logits_to_keep=1)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
    def test_no_valid_targets(self):
        from portable.configuration_alloy import AlloyConfig
        from portable.modeling_alloy import AlloyForCausalLM

        model = AlloyForCausalLM(AlloyConfig(**self.cfg.hf_config())).train()
        model.load_state_dict(self.cfg.build().state_dict())
        ids = torch.arange(12).view(2, 6)
        for x in (ids[:, :1], ids):
            for options in ({}, {"loss_only": True}, {"logits_to_keep": 1}):
                with self.subTest(length=x.size(1), options=options):
                    model.zero_grad(set_to_none=True)
                    out = model(x, labels=torch.full_like(x, -100), ce_chunk_rows=3, **options)
                    self.assertEqual(out.loss.item(), 0.0)
                    out.loss.backward()
                    self.assertIsNotNone(model.embedding.weight.grad)
                    for param in model.parameters():
                        if param.grad is not None:
                            self.assertEqual(param.grad.count_nonzero().item(), 0)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
    def test_empty_shift_with_only_untied_head_trainable(self):
        from portable.configuration_alloy import AlloyConfig
        from portable.modeling_alloy import AlloyForCausalLM

        cfg = replace(self.cfg, tie_embeddings=False)
        model = AlloyForCausalLM(AlloyConfig(**cfg.hf_config())).train()
        model.load_state_dict(cfg.build().state_dict())
        model.requires_grad_(False)
        model.lm_head.requires_grad_(True)
        ids = torch.tensor([[1]])
        out = model(ids, labels=ids, loss_only=True)
        self.assertEqual(out.loss.item(), 0.0)
        out.loss.backward()
        self.assertEqual(model.lm_head.weight.grad.count_nonzero().item(), 0)
