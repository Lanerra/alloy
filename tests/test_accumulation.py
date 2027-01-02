"""Compare accumulated token-weighted loss and gradients against one batch."""
import importlib.util
import tempfile
import unittest

import torch


@unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers")
class AccumulationTest(unittest.TestCase):
    def setUp(self):
        from portable.configuration_alloy import AlloyConfig
        from portable.modeling_alloy import AlloyForCausalLM
        torch.manual_seed(3901)
        self.model = AlloyForCausalLM(AlloyConfig(
            vocab_size=97, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=64, max_position_embeddings=64, field_layers=(),
            attention_layers=(0,), use_cache=False,
        ))
        self.ids = torch.randint(9, 95, (3, 11))
        self.labels = self.ids.clone()
        self.labels[1, 2:] = -100
        self.labels[2, 1:] = -100

    def grads(self):
        return {k: p.grad.detach().clone() for k, p in self.model.named_parameters() if p.grad is not None}

    def reference(self):
        self.model.zero_grad(set_to_none=True)
        loss = self.model(self.ids, labels=self.labels).loss
        loss.backward()
        grad = self.grads()
        self.model.zero_grad(set_to_none=True)
        return loss.detach(), grad

    def test_manual_accumulation(self):
        ref, grad = self.reference()
        for kwargs, count in [({}, 11), (dict(logits_to_keep=1), torch.tensor([11])),
                              (dict(loss_only=True), torch.tensor(11))]:
            self.model.zero_grad(set_to_none=True)
            loss = 0
            for ids, labels in zip(self.ids, self.labels, strict=True):
                out = self.model(ids[None], labels=labels[None], ce_chunk_rows=3,
                                 num_items_in_batch=count, **kwargs)
                out.loss.backward()
                loss += out.loss.detach()
            torch.testing.assert_close(loss, ref, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(self.grads(), grad, atol=1e-5, rtol=1e-5)

    def test_empty_and_aliased(self):
        collate = self.model.trainer_collator(lambda ids: {"labels": ids, "input_ids": ids})
        batch = collate(self.ids)
        self.assertTrue((batch["labels"][:, 0] == -100).all())
        self.assertTrue((batch["input_ids"] >= 0).all())
        for width in (1, 11):
            ids = self.ids[:, :width]
            for loss_only in (False, True):
                self.model.zero_grad(set_to_none=True)
                loss = self.model(ids, labels=torch.full_like(ids, -100), loss_only=loss_only,
                                  ce_chunk_rows=3, num_items_in_batch=0).loss
                loss.backward()
                self.assertEqual(loss.item(), 0)
                self.assertTrue(all((x == 0).all() for x in self.grads().values()))

    @unittest.skipUnless(importlib.util.find_spec("accelerate"), "optional Accelerate")
    def test_trainer_window(self):
        from transformers import Trainer, TrainingArguments, default_data_collator
        ref, grad = self.reference()
        samples = [dict(input_ids=ids, labels=labels)
                   for ids, labels in zip(self.ids, self.labels, strict=True)]
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(
                model=self.model,
                args=TrainingArguments(output_dir=tmp, use_cpu=True, report_to="none",
                                       gradient_accumulation_steps=4, per_device_train_batch_size=1),
                data_collator=self.model.trainer_collator(default_data_collator),
            )
            self.assertTrue(trainer.model_accepts_loss_kwargs)
            it = iter([trainer.data_collator([example]) for example in samples])
            batches, count = trainer.get_batch_samples(it, 4, torch.device("cpu"))
            self.assertEqual(int(count), 11)
            trainer.current_gradient_accumulation_steps = len(batches)
            loss = sum(trainer.training_step(self.model, batch, count) for batch in batches)
            torch.testing.assert_close(loss, ref, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(self.grads(), grad, atol=1e-5, rtol=1e-5)
