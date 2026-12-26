---
title: Blanc-Ai Demo
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: mit
models:
  - MrVempiree/Blanc-Ai
---

# Blanc-Ai Demo

A small Gradio demo for **Blanc-Ai**, a 10.04M-parameter language model
trained from scratch by Lavish Gangwar.

**Honest status:** checkpoint step 2,400, train loss 4.02, held-out
test loss 4.08. Generated samples are still weak and often garbled.
This Space is prepared in the repository; publishing it happens from
the author's Hugging Face account.

- Model: https://huggingface.co/MrVempiree/Blanc-Ai
- Code: https://github.com/MrVempiree/Blanc-Ai
- License: MIT

## Deployment Notes

- `space/requirements.txt` pins `gradio==5.0.0` (matching `sdk_version` above)
  and installs `blanc-ai` directly from GitHub until it is published on PyPI.
- `app.py` downloads `config.json` alongside `blanc_nano.npz` and `vocab.json`
  (falling back to `blanc_ai`'s `DEFAULT_CONFIG` if `config.json` is absent).
- Set Temperature to `0.0` for deterministic greedy decoding, or change Seed
  for different sampled outputs.
