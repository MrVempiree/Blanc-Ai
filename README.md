# Blanc-Ai

Blanc-Ai is a **10.04M parameter** language model trained from scratch by
**Lavish Gangwar** — no pretrained base model, own tokenizer, own training
code, trained on CPU.

- **Model size:** 10.04M parameters
- **Architecture:** Transformer, 5 layers, 8 heads, d_model 320, context 96,
  vocabulary 12,000
- **Training:** step 2,400, masked SFT loss on assistant answers
- **Train loss:** 4.02
- **Held-out test loss:** 4.08
- **Dataset:** about 10.16 lakh cleaned instruction examples
  (Hinglish, English, Hindi and many other languages), focused on
  cybersecurity and bug bounty, plus coding, research and general topics

## Honest status

This is a **learning model, not an expert**. Sample answers are still weak
and often garbled — 10.04M parameters and 2,400 steps are far too little for
fluent, expert answers. The loss numbers above are real and measured on
held-out data; the quality claim stops there. No expert claim is made.

## Files

- `blanc_nano.npz` — model weights
- `vocab.json` — tokenizer vocabulary
- `metrics_xl.json` — training metrics and configuration

## Hugging Face

The same model is also on Hugging Face:
https://huggingface.co/MrVempiree/Blanc-Ai

## Author

Lavish Gangwar — Cybersecurity Researcher
GitHub: https://github.com/MrVempiree

**Model weights:** Download `blanc_nano.npz` from the [Blanc-Ai model weights release](https://github.com/MrVempiree/Blanc-Ai/releases/tag/blanc-ai-model).
