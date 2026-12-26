---
license: mit
language:
  - en
  - hi
tags:
  - text-generation
  - cybersecurity
  - bug-bounty
  - from-scratch
pipeline_tag: text-generation
---

# Blanc-Ai

**Blanc-Ai** is a **10.04M parameter** language model trained **from scratch** by **Lavish Gangwar** (Cybersecurity Researcher). No pretrained base model was used — the tokenizer, Transformer, training loop, and dataset pipeline were built for this project.

- Hugging Face: https://huggingface.co/MrVempiree/Blanc-Ai
- GitHub: https://github.com/MrVempiree/Blanc-Ai

## Honest status

This is a **learning model, not an expert**. At the current checkpoint the generated samples are still weak and often garbled. It is published open source so the work, the metrics, and the mistakes are all visible — not as a finished product.

| Metric | Value |
| --- | --- |
| Parameters | 10.04M |
| Training steps | 2,400 |
| Train loss (last 50) | 4.02 |
| Held-out test loss (masked) | 4.08 |
| Batch size | 12 |
| Learning rate | 0.0008 |

Loss is masked SFT loss: computed only on assistant answer tokens plus the end-of-sequence token. Train and test loss are close, which means the model is learning general patterns rather than memorizing the training set — but 2,400 steps on a dataset this size is far from enough for clean answers.

## Architecture

| Setting | Value |
| --- | --- |
| Vocabulary size | 12,000 |
| d_model | 320 |
| Layers | 5 |
| Attention heads | 8 |
| Context length | 96 |

A standard decoder-only Transformer with multi-head self-attention and MLP blocks, trained with Adam on CPU using NumPy and a small custom C matrix-multiply kernel (`sgemm.c`).

## Dataset

The model was trained on a cleaned dataset of **1,016,471 examples** (965,647 train / 50,824 held-out test), mostly Hinglish and English, focused on authorized cybersecurity, bug bounty, coding, research, writing, and general knowledge. Duplicates, template padding, fake claims, and useless rows were removed before training (117,400 rows removed in cleaning).

This repository includes `dataset_sample.jsonl` — a 1,000-example sample of that dataset so the format and quality can be inspected. The full cleaned dataset is about 1.4 GB and is not included here.

Each example is JSONL with `lang`, `category`, and `messages` (system / user / assistant).

Safety rule baked into the data: only authorized testing, bug bounty, responsible disclosure, and defensive security. No illegal hacking, malware, or credential-theft content.

## Files

| File | What it is |
| --- | --- |
| `blanc_nano.npz` | Model weights (NumPy archive, ~40 MB). On Hugging Face in this repo; on GitHub as a release asset: https://github.com/MrVempiree/Blanc-Ai/releases/tag/blanc-ai-model |
| `vocab.json` | Tokenizer vocabulary (12,000 tokens) |
| `config.json` | Architecture configuration |
| `metrics_xl.json` | Full training metrics, loss curve included |
| `train_xl.py` | Training code for this model |
| `blanc.py` | Model definition code |
| `sgemm.c` | Custom C matrix-multiply kernel used to speed up CPU training |
| `dataset_sample.jsonl` | 1,000-example sample of the training dataset |
| `BLUEPRINT.md` | The full design blueprint for Blanc |
| `LICENSE` | MIT license |

## Loading the weights

The weights are a plain NumPy `.npz` archive — no framework lock-in:

```python
import numpy as np

weights = np.load("blanc_nano.npz")
print(weights.files)          # list of parameter arrays
for name in weights.files:
    print(name, weights[name].shape)
```

Pair the weights with `vocab.json` for tokenization and `config.json` for the architecture. The model code in `blanc.py` and the training code in `train_xl.py` show exactly how the parameters are used.

## License

MIT License — Copyright (c) 2026 Lavish Gangwar. See `LICENSE`. You are free to use, copy, modify, and distribute this model and code with the license notice kept.
