# Blanc-Ai — Evaluation Results

Measured results only. No capability is claimed before it is measured.

**Checkpoint date:** 2026-12-23 (step 2,400 checkpoint)
**Results published:** 2026-12-26
**Author:** Lavish Gangwar — Cybersecurity Researcher

## Quick facts

| | |
| --- | --- |
| Model | Blanc-Ai |
| Parameters | 10.04M (10,036,160) |
| Architecture | Decoder-only Transformer, trained from scratch |
| Layers / heads / d_model | 5 / 8 / 320 |
| Vocabulary | 12,000 |
| Context length | 96 |
| Training steps | 2,400 |
| Batch size | 12 |
| Learning rate | 0.0008 |
| License | MIT |

## Loss (measured)

Loss is **masked SFT loss**: computed only on assistant answer tokens
plus the end-of-sequence token. It is not directly comparable with
unmasked stream loss from other setups.

| Metric | Value | When |
| --- | --- | --- |
| Train loss (last 50 steps) | 4.0229 | step 2,400, 2026-12-23 |
| Held-out test loss (masked, final eval) | 4.0797 | step 2,400, 2026-12-23 |
| Held-out test loss (masked, step eval) | 4.0684 | step 2,400, 2026-12-23 |
| Train loss at step 50 | 7.9978 | 2026-12-23 |
| Held-out test loss at step 50 | 6.7041 | 2026-12-23 |

Dataset: 1,016,471 cleaned examples (965,647 train / 50,824 held-out
test). Note on the close train/test loss gap: `train_xl.py` draws
`2,400 × 12 = 28,800` samples with replacement from 965,647 training
examples (~**0.03 epochs**), so ~97% of the training set has not been
seen yet — memorization is not yet possible at this stage. Full loss
curve: `metrics_xl.json`.

> **Reporting notes on `metrics_xl.json` (measured run):**
> - `"loss_first50": 4.2415` came from the resumed run's `losses[-200:]`
>   tail (around step 1,850–1,900), **not** steps 1–50 (`7.9978` in
>   `progress[0]`).
> - `elapsed_sec` in `progress` reset on each checkpoint resume
>   (steps 100, 150, 450, 500, 850, 1250, 1650, 2050, 2100). Summing
>   each run segment gives ~**24,113.5s** (~6.7 hours) total across runs.

## Honest samples (step 2,400)

Real generations from the checkpoint, unedited. **None of the 8 test
samples was cleanly correct.** Identity fragments appear, the rest is
broken. This is the current truth of the model.

| Prompt | Output (truncated) | Verdict |
| --- | --- | --- |
| tum kaun ho bhai? | "nahi hai. main 15 ka kaam, yahan lehja..." | Garbled |
| xss kya hota hai? | "main nuksan:, ke ya bade data ke saath rakho..." | Garbled |
| bug report kaise likhu? | "report me dohra assert, exact aur apne a ye hai..." | Garbled |
| what is sql injection? | "one presenting data,. for — broh, but what the rakhu..." | Garbled |
| idor kya hota hai bhai? | "sabse pehle sabse badi check karo, asar..." | Fragments only |
| company ne bounty mana kar diya, ab kya? | "nahi broh, ek baar ke liye apne. your own session..." | Garbled |
| profiler bug report karu kya? | "report me line ke ka endpoint, asal ye hai..." | Garbled |
| python me list reverse kaise karu? | "pehle test karo: ) assert kar alag..." | Garbled |

Full sample text is in `metrics_xl.json` under `samples`.

## Architecture note: Transformer vs classifier

Blanc-Ai is a real decoder-only Transformer language model: it learns
next-token prediction with multi-head self-attention over a 12,000-token
vocabulary. That is a different thing from a classifier-style system
(n-gram embeddings + linear softmax over fixed answer classes), which
can only pick from pre-written answer classes.

The honest trade-off at this size: a classifier's output reads clean
because it is selected, while a small undertrained Transformer's output
is generated token by token and currently garbles. The Transformer's
ceiling is higher — with more training, better data, and a larger size
(30–50M), generated answers can become clean. At step 2,400 they are
not clean yet, and this file will say so until measured samples change.

## What is not claimed

- Not an expert system, not a production assistant
- No benchmark score is claimed; no standard benchmark has been run yet
- Samples above are the measured state, not a best-of selection

## Next evaluation steps

- [ ] Re-run the same 8 prompts at every new checkpoint, publish all outputs
- [ ] Add a small held-out question set with dated scores
- [ ] Publish loss + samples together at each release
