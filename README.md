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

<div align="center">

# Blanc-Ai

### A 10.04M-parameter language model trained from scratch

**Built by [Lavish Gangwar](https://github.com/MrVempiree) — Cybersecurity Researcher**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-MrVempiree%2FBlanc--Ai-orange)](https://huggingface.co/MrVempiree/Blanc-Ai)
[![GitHub](https://img.shields.io/badge/GitHub-MrVempiree%2FBlanc--Ai-black)](https://github.com/MrVempiree/Blanc-Ai)
[![Parameters](https://img.shields.io/badge/Parameters-10.04M-blue)](#architecture)
[![Trained from scratch](https://img.shields.io/badge/Trained-from%20scratch-green)](#overview)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Honest Status](#honest-status)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Quick Start](#quick-start)
- [Python Package](#python-package)
- [Demo](#demo)
- [Evaluation](#evaluation)
- [Repository Structure](#repository-structure)
- [Roadmap](#roadmap)
- [Author](#author)
- [Citation](#citation)
- [License](#license)

---

## Overview

**Blanc-Ai** is a **10.04M-parameter** decoder-only Transformer language model trained **entirely from scratch** — no pretrained base model, no fine-tuning of someone else's weights. The tokenizer, model code, training loop, and dataset pipeline were built specifically for this project.

The model is focused on **authorized cybersecurity and bug bounty work**, alongside coding, research, writing, and general knowledge, in English and Hinglish.

This project is published open source so the work, the metrics, and the limitations are all visible and reproducible.

| | |
| --- | --- |
| **Model** | Blanc-Ai |
| **Parameters** | 10.04M |
| **Architecture** | Decoder-only Transformer |
| **Training** | From scratch, CPU, NumPy + custom C kernel |
| **Focus** | Authorized cybersecurity, bug bounty, coding, research |
| **Languages** | English, Hindi (Hinglish) |
| **License** | MIT |

---

## Honest Status

> **This is a learning model, not an expert system.** At the current checkpoint, generated samples are still weak and often garbled. The numbers below are published exactly as measured — nothing is rounded up or hidden.

| Metric | Value |
| --- | --- |
| Parameters | 10.04M |
| Training steps | 2,400 |
| Train loss (last 50 steps) | 4.02 |
| Held-out test loss (masked) | 4.08 |
| Batch size | 12 |
| Learning rate | 0.0008 |
| Training examples | 965,647 |
| Held-out test examples | 50,824 |

Loss is **masked SFT loss**, computed only on assistant answer tokens plus the end-of-sequence token. At 2,400 steps × batch 12 = 28,800 draws with replacement (~0.03 epochs of 965,647 training examples), ~97% of the dataset has not been seen yet — train and test loss remain close largely because the model is still early in training and far from memorization. More training, better data, and evaluation are still needed for clean, reliable answers.

**What Blanc-Ai is not:**

- Not a production assistant
- Not a cybersecurity expert
- Not a replacement for human review of any security finding

**Safety rule baked into the training data:** only authorized testing, bug bounty, responsible disclosure, and defensive security. No illegal hacking, malware, or credential-theft content.

---

## Architecture

| Setting | Value |
| --- | --- |
| Vocabulary size | 12,000 |
| Model dimension (`d_model`) | 320 |
| Transformer layers | 5 |
| Attention heads | 8 |
| Context length | 96 |
| Parameters | 10.04M |

A standard decoder-only Transformer with multi-head self-attention and MLP blocks, trained with Adam on CPU using NumPy and a small custom C matrix-multiply kernel ([`training/sgemm.c`](training/sgemm.c)). The full configuration is in [`config.json`](config.json), and the complete training metrics, including the loss curve, are in [`metrics_xl.json`](metrics_xl.json).

---

## Dataset

The model was trained on a cleaned dataset of **1,016,471 examples** (965,647 train / 50,824 held-out test), mostly Hinglish and English, covering:

- Authorized cybersecurity and bug bounty methodology
- Coding across multiple languages
- Research, writing, and communication
- Mathematics and reasoning
- General knowledge and everyday topics
- Model identity, rules, and jailbreak resistance

Before training, the dataset was cleaned: exact and near duplicates, template padding, fake claims, and useless rows were removed (**117,400 rows removed**), and the clean set was reconciled against the original count.

This repository includes [`data/dataset_sample.jsonl`](data/dataset_sample.jsonl) — a **1,000-example sample** so the format and quality can be inspected. The full cleaned dataset is about 1.4 GB and is not included in this repository.

Each example is one JSON line:

```json
{
  "lang": "hinglish",
  "category": "bugbounty",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

The full design blueprint for Blanc is in [`docs/BLUEPRINT.md`](docs/BLUEPRINT.md).

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the weights

- **Hugging Face:** [`blanc_nano.npz`](https://huggingface.co/MrVempiree/Blanc-Ai) is included in the model repository.
- **GitHub:** download `blanc_nano.npz` from the [model weights release](https://github.com/MrVempiree/Blanc-Ai/releases/tag/blanc-ai-model).

### 3. Load the weights

The weights are a plain NumPy `.npz` archive — no framework lock-in:

```python
import json
import numpy as np

# Model weights
weights = np.load("blanc_nano.npz")
print(weights.files)  # list of parameter arrays
for name in weights.files:
    print(name, weights[name].shape)

# Architecture and tokenizer
config = json.load(open("config.json"))
vocab = json.load(open("vocab.json"))
print(config)
```

Pair the weights with [`vocab.json`](vocab.json) for tokenization and [`config.json`](config.json) for the architecture. The model definition in [`src/blanc.py`](src/blanc.py) and the training code in [`training/train_xl.py`](training/train_xl.py) show exactly how the parameters are used.

---

## Python Package

A pure-NumPy inference package is prepared in this repository
([`blanc_ai/`](blanc_ai/), [`pyproject.toml`](pyproject.toml)).

> **Honest status:** the package is ready, but it is **not published on
> PyPI yet**. Publishing will happen from the author's PyPI account.
> Until then, install from a local clone:

```bash
git clone https://github.com/MrVempiree/Blanc-Ai
cd Blanc-Ai
pip install .
```

Then download `blanc_nano.npz` and `vocab.json` (see Quick Start) and:

```python
from blanc_ai import load_model

model = load_model("blanc_nano.npz", "vocab.json", "config.json")
print(model.generate("user: xss kya hota hai? blanc:", max_new_tokens=40))
```

Once published, the intended install will be `pip install blanc-ai`.
Samples are still weak at this checkpoint — see Evaluation below.

---

## Demo

A Gradio demo is prepared in [`space/`](space/) for a Hugging Face
Space: it downloads the weights from the model repo and generates on
CPU, with an honest note that samples are still weak.

> **Honest status:** the Space code is ready and syntax-tested, but the
> Space is **not published yet**. Publishing will happen from the
> author's Hugging Face account.

---

## Evaluation

Measured results, dated, with unedited samples:
[`eval/RESULTS.md`](eval/RESULTS.md).

- Checkpoint step 2,400 (2026-12-23): train loss **4.0229**,
  held-out test loss **4.0797** (masked SFT loss)
- 8 test prompts, **none cleanly correct yet** — samples are garbled
- No benchmark score is claimed; none has been run yet


---

## Repository Structure

```text
Blanc-Ai/
├── README.md                  # This file
├── LICENSE                    # MIT license
├── config.json                # Architecture configuration
├── vocab.json                 # Tokenizer vocabulary (12,000 tokens)
├── metrics_xl.json            # Training metrics and loss curve
├── requirements.txt           # Python dependencies
├── CONTRIBUTING.md            # How to contribute
├── pyproject.toml             # Python package metadata (PyPI-ready, unpublished)
├── blanc_ai/                  # Pure-NumPy inference package
│   ├── __init__.py
│   └── model.py               # Weights loading + generation
├── space/                     # Gradio demo for HF Space (prepared, unpublished)
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
├── eval/
│   └── RESULTS.md             # Dated measured results and honest samples
├── src/
│   └── blanc.py               # Model definition
├── training/
│   ├── train_xl.py            # Training code for this model
│   └── sgemm.c                # Custom C matrix-multiply kernel
├── data/
│   └── dataset_sample.jsonl   # 1,000-example dataset sample
└── docs/
    └── BLUEPRINT.md           # Full design blueprint
```

| File | Description |
| --- | --- |
| `blanc_nano.npz` | Model weights (~40 MB). On Hugging Face in the model repo; on GitHub as a [release asset](https://github.com/MrVempiree/Blanc-Ai/releases/tag/blanc-ai-model) |
| `config.json` | Architecture configuration |
| `vocab.json` | Tokenizer vocabulary |
| `metrics_xl.json` | Full training metrics, loss curve included |
| `src/blanc.py` | Model definition code |
| `training/train_xl.py` | Training code |
| `training/sgemm.c` | Custom C kernel for faster CPU training |
| `data/dataset_sample.jsonl` | Dataset sample for inspection |
| `docs/BLUEPRINT.md` | Design blueprint |

---

## Roadmap

- [ ] Continue training beyond the current 2,400-step checkpoint
- [ ] Improve dataset quality with verified, deduplicated examples
- [x] Publish dated evaluation results with honest samples ([`eval/RESULTS.md`](eval/RESULTS.md))
- [ ] Publish the Python package on PyPI from the author's account
- [ ] Publish the Gradio demo Space from the author's account
- [ ] Add a proper evaluation suite with held-out benchmarks
- [ ] Publish generation examples as quality improves
- [ ] Explore a larger model once the training pipeline is proven

Progress will be reported with real metrics at each step. No capability will be claimed before it is measured.

---

## Author

**Lavish Gangwar** — Cybersecurity Researcher

Independent security researcher working on responsible disclosure and bug bounty, and building Blanc, his own trained AI, from scratch.

- GitHub: [github.com/MrVempiree](https://github.com/MrVempiree)
- Hugging Face: [huggingface.co/MrVempiree](https://huggingface.co/MrVempiree)

---

## Citation

If you use Blanc-Ai in your work, please cite it as:

```bibtex
@misc{gangwar2026blancai,
  author       = {Lavish Gangwar},
  title        = {Blanc-Ai: A 10.04M-Parameter Language Model Trained From Scratch},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/MrVempiree/Blanc-Ai}},
  note         = {Open-source learning model focused on authorized cybersecurity and bug bounty}
}
```

---

## License

MIT License — Copyright (c) 2026 Lavish Gangwar. See [`LICENSE`](LICENSE) for the full text.

You are free to use, copy, modify, and distribute this model and code, provided the license notice is kept.
