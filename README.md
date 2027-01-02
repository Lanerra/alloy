# Alloy

Train a recurrent language model from scratch, change its architecture, and export the result to Hugging Face Transformers.

This repo includes the native Alloy model, CUDA field kernels, Hybrid Muon/AdamW optimizer and 32,768-token tokenizer used by the 161M preview. A single-device training script lets you use your own text. You can run the 67M example offline on a CPU once the dependencies are installed.

| Configuration | Parameters | Layers | Context limit | Purpose |
|:--|--:|--:|--:|:--|
| [161m.json](configs/161m.json) | 160,652,000 | 16 | 8,192 | Released Base architecture |
| [67m.json](configs/67m.json) | 66,722,152 | 12 | 8,192 | Alloy v4.7 with tied embeddings and local attention |

The 67M preset is provided for training from scratch. Pretrained 161M weights are available for [Base](https://huggingface.co/Lantern-Field/Alloy-161M-Base-Preview) and [SFTv5](https://huggingface.co/Lantern-Field/Alloy-161M-Preview). Training starts from random initialization unless you supply weights or resume a run.

## Train your first Alloy

Use Python 3.11 or newer. Install [PyTorch](https://pytorch.org/get-started/locally/) for your machine first. For NVIDIA GPUs, use Linux with a CUDA build of PyTorch and its matching Triton package. The CPU path uses standard PyTorch operations.

Run these commands from the repo root in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python train.py --config configs/67m.json
python prepare.py examples/lighthouse.txt --out data/demo.bin
python train.py --config configs/67m.json --data data/demo.bin --out runs/demo \
  --device cpu --seq-len 32 --steps 3
python export.py runs/demo/latest.pt --out exports/demo
python sample.py exports/demo/model.safetensors --config configs/67m.json \
  --prompt "At dawn" --tokens 16
```

The first command after installation prints the 67M parameter count and exits. Without a config, the trainer defaults to 161M. The 67M example runs three optimizer updates on the included story. Allow about 1 GB of disk space for the checkpoint and export. Expect nonsense from that sample. On machines with many CPU cores, setting `OMP_NUM_THREADS=1` can speed up the 67M example.

## Train on your own text

Pass one or more UTF-8 text files or JSON Lines files. Each plain file is one document. Each nonempty line of a `.jsonl` file must be an object with a string `text` field. Use JSON Lines for large collections so only one document needs to fit in memory. Set aside independent validation documents before preparing either file.

```bash
python prepare.py my_train.jsonl --out data/train.bin
python prepare.py my_val.jsonl --out data/val.bin
python train.py --config configs/161m.json --device cuda --precision bf16 \
  --data data/train.bin --val data/val.bin --out runs/first-161m \
  --seq-len 512 --batch-size 2 --accum 4 --steps 1000 \
  --warmup 50 --cooldown 150 --lr 0.00042 --save-every 100
```

This example scores 4,096 next-token targets per update, or 4,096,000 in total. Adjust the batch and sequence length to fit your hardware. The default optimizer uses Muon NS-5 for hidden matrices and AdamW for the remaining parameters. Use `--optimizer adamw` for AdamW throughout. Run `python train.py --help` for all options.

- **Sampling** uses random fixed-length windows with replacement from a memory-mapped stream of little-endian uint16 token IDs. An end-of-document token separates documents. A window can cross that boundary. Every position predicts the next token, including across boundaries. Each file needs at least `seq_len + 1` tokens.
- **Precision** defaults to FP32. CUDA BF16 autocast keeps the model parameters in FP32.
- **Loss memory** is controlled by `--ce-chunk-rows` (default 1,024). Training and validation project up to this many target positions at a time, averaging the loss over all targets. For two 8,192-token sequences, each BF16 logits tensor takes at most 64 MiB instead of 1 GiB. Other activations and loss intermediates need additional memory. Training recomputes the output projection and cross-entropy during backward for chunked batches. This can cost time and change floating-point rounding. Use `--ce-chunk-rows 0` for the original dense loss.
- **Logging** writes the settings and input hashes to `run.json`. Each line of `metrics.jsonl` records a step, cumulative targets, base learning rate, training loss, gradient norm before clipping and update time. Validation samples the same seeded windows at each save. The loss is mean cross-entropy in nats per target.
- **Saving** replaces `latest.pt` atomically at the configured interval and at the final update. Keep enough space for the old and new checkpoints during a save. Use a fresh output directory for each command. Only load trusted training checkpoints.

## Change the architecture

Copy a JSON config, edit it, then run `python train.py --config path/to/your.json` to check its size. The layer order is read from left to right. Each character adds one mixer and one SwiGLU feed-forward block.

| Mixer | 67M layers | 161M layers |
|:--|:--|:--|
| **C** · Short gated convolution with four taps | 1, 4, 5, 12 | 1, 3, 6, 10, 13 |
| **R** · Recurrent delta field with 32 cells per head | 3, 6, 9, 11 | 2, 4, 7, 8, 11, 12, 14, 15 |
| **S** · Sliding attention over the latest 32 tokens | 2, 8 | None |
| **A** · Full causal attention | 7, 10 | 5, 9, 16 |

Layer numbers start at 1. The 67M layout is `CSRCCRASRARC`. It shares one weight matrix between the input embeddings and output projection (`tie_embeddings`). With `v1_resid` enabled, the first sliding attention layer passes its value vectors to the later full attention layers through learned gates. If the layout has no sliding attention, the first full attention layer supplies the values. The 161M layout is `CRCRACRRACRRCRRA` and disables both options.

Change `dim` and `heads` together. Their quotient must be an even integer from 2 to 128. Both presets use 64. The `ff` and `gconv_inner` settings control the SwiGLU and convolution widths. Set `mup_base_dim` to `null` to disable width and depth scaling, as in the 67M preset. The 161M preset uses a reference width of 512 and depth of 12. See [model.py](alloy/model.py) for initialization and optimizer scaling.

The training window `--seq-len` can be shorter than `max_len`. Layouts with sliding attention require `max_len` divisible by 32. To try a wider version of the 67M model, set `dim` to 640 and `heads` to 10. Use the same config for training and sampling. Changing a model's depth or width generally requires new weights.

## Resume or initialize from weights

To pause a planned run at a known boundary, add `--stop-after` while keeping the total schedule fixed.

```bash
python train.py --config configs/67m.json --data data/demo.bin --seq-len 32 \
  --steps 10 --stop-after 5 --out runs/first-half
python train.py --config configs/67m.json --data data/demo.bin --seq-len 32 \
  --steps 10 --resume runs/first-half/latest.pt --out runs/second-half
```

Resume restores the model, optimizer, step and random states. Keep the same architecture, device type, precision, data, seed and schedule. Omit `--ce-chunk-rows` to reuse the saved setting. Older checkpoints resume with dense loss. To start a new schedule with fresh optimizer state, pass `--weights path/to/model.safetensors` instead. For example, use the downloaded Base weights with `configs/161m.json`. Match the tokenizer, layout and RoPE settings of the source model. Tensor shapes alone cannot validate these choices.

## Use an export in Transformers

The export contains FP32 safetensors, tokenizer files, configuration and portable inference code. The example below uses Transformers 4.57.6. Review the two Python files in [portable](portable/) before enabling custom code.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "exports/demo"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True).eval()
inputs = tok("At dawn", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

Exports return logits by default. Pass unshifted labels with the same shape as the token IDs and set ignored positions to `-100`. The loss averages over all valid next-token targets, even when you request just the last logit with `logits_to_keep=1`. A batch with no valid targets returns zero loss. Skip such batches if you also want to avoid an optimizer update.

For lower-memory fine-tuning or validation, use `model(input_ids=ids, labels=labels, loss_only=True)`. This skips the returned logits, disables caching by default and projects up to `ce_chunk_rows=1024` targets at once. With gradients enabled, long recurrent layers recompute 64-token blocks during backward to reduce saved state. This trades extra computation for memory.

Sliding attention processes up to 256 queries per block with 31 preceding keys. During cached generation, each sliding layer retains at most 31 previous keys and values per head. The current token completes its 32-token window. Full attention layers retain the entire prefix, and the export keeps a prefix padding mask for positions. Only the 67M preset uses sliding attention. To update an older export, run `export.py` again with a fresh output directory.

## How this relates to the preview

The [Base checkpoint](https://huggingface.co/Lantern-Field/Alloy-161M-Base-Preview) received 11.85 billion active targets. The first 8B used a 2,048-token limit and RoPE base 50,000. Context extension added 1.5B targets, followed by 2.35B of cooldown at an 8,192-token limit and RoPE base 500,000. The 161M configuration here uses the final geometry. SFTv5 subsequently added 44M supervised targets and 20M replay targets.

This repo provides an independent way to train the architecture. The original runs used a curated curriculum, variable-length batches, weighted distributed training, hardware-specific FP8 optimizations and separate supervised fine-tuning. Those pipelines, datasets, optimizer snapshots and trained weights are outside this release. The examples make no promise of matching the published scores or training cost.

## Tests and license

```bash
python -m unittest discover -s tests -v
```

The tests check both preset geometries, a custom architecture, causality, data preparation, training, resume and export. Installing `transformers==4.57.6` also enables an offline comparison of exported logits. Tests use temporary files and CPU execution.

[Apache License 2.0](LICENSE)

### Full attention and padding

For an unpadded prompt, omit `attention_mask` when possible. The exported
Transformers model also recognizes an all-ones mask on eager multi-token
prefill. Checking an explicit mask can synchronize an accelerator once per
prefill. During compilation or CUDA graph capture it skips the host check.
Keep the padding mask for mixed-length batches. Existing exports retain their
own modeling code until exported again.

For left-padded batches the portable model can prefill each valid suffix
separately. Irregular masks and cached multi-token chunks use up to 128
queries per attention call with the correct prefix offset. Backward
recomputes explicit masks as needed. The native packing helper also accepts
`compact_attention=True` for document-aware segmentation or bounded tiles.
Existing callers that request the default dense document mask keep its
tensor interface. Full attention still uses quadratic arithmetic, and the
full-attention KV cache grows with context length.

### Gradient accumulation with Transformers Trainer

When microbatches contain different numbers of valid targets, use a single
denominator for the accumulation window. Wrap your existing **final** collator
so Trainer versions that count labels before shifting (including 4.57.6)
exclude column zero. This also works when Trainer counts after shifting.

```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=model.trainer_collator(data_collator),
)
```

The wrapper copies labels and sets their first column to `-100`. Your
collator still owns padding, prompt and document-boundary exclusions.
Without this step, pre-shift counters overcount whenever column zero is
supervised. For a custom training loop, pass `num_items_in_batch` equal to
the sum of `(labels[:, 1:] != -100).sum()` over the entire window on each
forward. Sum the resulting gradients without dividing again by the number
of microbatches. Omit the count for the usual per-forward mean. Trainer
handles device averaging when configured to average tokens across devices.
