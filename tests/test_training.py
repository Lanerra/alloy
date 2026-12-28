"""Offline tests. Run with python -m unittest discover -s tests -v."""

import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from alloy.config import EOD, PORTABLE, ROOT, Config, load_weights
from alloy.inference import generate
from export import export
from prepare import prepare
from train import arguments, learning_rate, train

SMALL = ROOT / "configs/67m.json"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_release_geometry(self):
        cfg = Config.read(ROOT / "configs/161m.json")
        self.assertEqual(cfg.hf_config(), json.loads((PORTABLE / "config.json").read_text()))
        model = cfg.build()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 160652000)
        self.assertEqual(len(model.state_dict()), 263)

    def test_67m_geometry(self):
        cfg = Config.read(SMALL)
        model = cfg.build()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 66_722_152)
        self.assertEqual(len(list(model.parameters())), 185)
        self.assertIs(model.embedding.weight, model.lm_head.weight)
        self.assertEqual(model.field_indices, (2, 5, 8, 10))
        self.assertEqual(model.swa_indices, (1, 7))
        self.assertEqual(model.v1_source_index, 1)
        self.assertEqual(model.v1_target_indices, {6, 9})
        self.assertEqual((cfg.max_len, cfg.rope_base), (8192, 500000))
        with self.assertRaises(ValueError):
            replace(cfg, max_len=63)
        with self.assertRaises(ValueError):
            replace(cfg, layout="RSC")

    def test_custom_shape_and_causality(self):
        cfg = replace(Config.read(SMALL), dim=96, heads=2, layout="RSAC", ff=256, gconv_inner=128)
        with self.assertRaises(ValueError):
            replace(cfg, heads=5)
        with self.assertRaises(ValueError):
            replace(cfg, layout="RAX")
        model = cfg.build().eval()
        x = torch.tensor([[1, 2, 3, 4, 5, 6]])
        other = x.clone()
        other[0, 3:] += 13
        y = model(x)
        torch.testing.assert_close(y[:, :3], model(other)[:, :3], atol=0, rtol=0)
        y[:, -1].square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        with torch.no_grad():
            result = generate(model, x[0].tolist(), max_new_tokens=2, stop_token_ids=())
            following = model(torch.cat([x, y[:, -1].argmax(-1, keepdim=True)], dim=1))
            self.assertEqual(result["out_ids"][-1], following[0, -1].argmax().item())

    def test_input_and_schedule(self):
        corpus = self.dir / "data.jsonl"
        corpus.write_text('{"text":"A short story."}\n{"text":"A second story."}\n')
        path = self.dir / "tokens.bin"
        prepare([corpus], path)
        self.assertEqual((np.fromfile(path, dtype="<u2") == EOD).sum(), 2)
        with self.assertRaises(FileExistsError):
            prepare([corpus], path)
        opts = arguments(
            [
                "--steps",
                "6",
                "--warmup",
                "2",
                "--cooldown",
                "2",
                "--data",
                str(path),
                "--out",
                str(self.dir / "out"),
            ]
        )
        for i, fraction in enumerate([0.5, 1, 1, 1, 0.505, 0.01], 1):
            self.assertAlmostEqual(learning_rate(opts, i), opts.lr * fraction)
        self.assertEqual(opts.ce_chunk_rows, 1024)

    def test_resume_export(self):
        data = self.dir / "data.bin"
        val = self.dir / "val.bin"
        prepare([ROOT / "examples/lighthouse.txt"], data)
        doc = self.dir / "validation.txt"
        doc.write_text(
            "We watched the sunrise over the mountains and set off along the trail. " * 3
        )
        prepare([doc], val)
        opts = [
            "--config",
            str(SMALL),
            "--data",
            str(data),
            "--steps",
            "3",
            "--accum",
            "2",
            "--seq-len",
            "12",
            "--val",
            str(val),
            "--val-batches",
            "1",
            "--cooldown",
            "1",
        ]

        def run(name, extra):
            dest = self.dir / name
            train(arguments(opts + ["--out", str(dest)] + extra))
            return dest / "latest.pt"

        chunked = ["--ce-chunk-rows", "7"]
        whole = run("whole", chunked)
        part = run("part", chunked + ["--stop-after", "1"])
        with self.assertRaisesRegex(ValueError, "settings or data"):
            run("bad", ["--resume", str(part), "--seed", "999"])
        final = run("resume", ["--resume", str(part)])
        a, b = load(whole), load(final)
        self.assertEqual(b["identity"]["ce_chunk_rows"], 7)
        self.assertEqual(b["step"], 3)
        self.assertTrue(torch.equal(a["sampler"], b["sampler"]))
        for k, param in a["model"].items():
            self.assertTrue(torch.equal(param, b["model"][k]), k)
        self.assertIn(
            "val_loss", json.loads((final.parent / "metrics.jsonl").read_text().splitlines()[-1])
        )
        out = self.dir / "export"
        export(final, out)
        self.assertEqual(
            json.loads((out / "tokenizer_config.json").read_text())["model_max_length"], 8192
        )
        weights = out / "model.safetensors"
        model = Config.read(SMALL).build()
        load_weights(model, weights)
        self.assertIs(model.embedding.weight, model.lm_head.weight)
        initial = Config.read(SMALL).build()
        for name in (
            "mixers.0.in_proj.weight",
            "mixers.1.qkv.weight",
            "mixers.2.value.weight",
            "mixers.6.v1_gate.weight",
            "lm_head.weight",
        ):
            self.assertFalse(torch.equal(initial.state_dict()[name], b["model"][name]), name)
        if importlib.util.find_spec("transformers"):
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(out, local_files_only=True)
            hf = AutoModelForCausalLM.from_pretrained(
                out, trust_remote_code=True, local_files_only=True
            )
            self.assertIs(hf.embedding.weight, hf.lm_head.weight)
            ids = tok("The tide was rising. " * 10, return_tensors="pt").input_ids
            self.assertGreater(ids.size(1), 32)
            with torch.no_grad():
                expected = model(ids)
                torch.testing.assert_close(
                    expected, hf(ids, use_cache=False).logits, rtol=1e-4, atol=1e-4
                )
                past = hf(ids[:, :31], use_cache=True).past_key_values
                tail = hf(ids[:, 31:], past_key_values=past, use_cache=True)
                torch.testing.assert_close(expected[:, 31:], tail.logits, rtol=1e-4, atol=1e-4)
                for i in model.swa_indices:
                    for kv in tail.past_key_values[i + 1][1:]:
                        self.assertEqual(kv.size(2), 31)
                        self.assertEqual(kv.untyped_storage().nbytes(), kv.nbytes)
        warm = run("warm", ["--weights", str(weights), "--optimizer", "adamw", "--stop-after", "1"])
        self.assertIsNotNone(load(warm)["initial_weights"])
