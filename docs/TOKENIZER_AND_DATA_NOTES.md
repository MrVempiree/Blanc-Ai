# Tokenizer & Dataset Diagnostics (Pre-Retraining Notes)

This note documents known limitations in the **step 2,400** checkpoint's
legacy tokenizer and sample dataset, measured with
[`training/inspect_data.py`](../training/inspect_data.py).

> **Backward compatibility:** `blanc_ai/model.py` and `src/blanc.py`
> intentionally keep the legacy `TOKEN_RE` unchanged so the published
> `blanc_nano.npz` + `vocab.json` checkpoint remains usable. Apply the
> fixes below on the **next retraining run** (with a rebuilt vocab).

## Findings (`data/dataset_sample.jsonl` + `vocab.json`, `ctx=96`)

1. **Underscores are silently dropped by `TOKEN_RE`**
   - Pattern: `re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)`
   - `_` is excluded from `[^\W_]+`, yet matched by `\w`, so `[^\w\s]`
     skips it too (`snake_case_var` -> `['snake', 'case', 'var']`,
     `__init__` -> `['init']`).
2. **Indic scripts are split into combining marks**
   - Python's `\w` excludes Unicode combining marks (`Mn`/`Mc`).
   - Example: `नमस्ते दुनिया कैसे हो` ->
     `['नमस', '्', 'त', 'े', 'द', 'ु', 'न', 'ि', 'य', 'ा', 'क', 'ै', 'स', 'े', 'ह', 'ो']`.
   - `vocab.json` contains **19 combining-mark-only tokens** out of 39
     non-ASCII tokens.
3. **High truncation rate at `context=96`**
   - **442 / 1,000 (44.2%)** sampled rows exceed 97 tokens (max length: 200),
     cutting off answers before `<eos>`.
   - Longest prompt reaches **95 tokens** (1 token shy of zero answer tokens).
   - OOV rate against `vocab.json`: **3.97%** (`3,335 / 84,026` tokens).
4. **Sample representativeness & unused `system` prompt**
   - `data/dataset_sample.jsonl` contains **0 cybersecurity/bug-bounty rows**
     (appears to be a sequential slice containing `writing_*40` and `maths40_*`
     template blocks).
   - Every row includes a `system` message (4 unique values in the sample),
     which `training/train_xl.py` currently ignores.

## Running the diagnostic

```bash
python3 training/inspect_data.py --data data/dataset_sample.jsonl --vocab vocab.json --context 96
```

## Recommendations for the next retraining run

- Replace `TOKEN_RE` with a subword tokenizer (BPE/SentencePiece) or a regex
  that preserves `_` and Unicode combining marks (`\p{M}`).
- Increase `context_length` (e.g., `256`–`512`) or filter/chunk long rows.
- Add a dedicated `<pad>` token instead of padding with `<unk>` (`0`).
- Refresh `data/dataset_sample.jsonl` with a stratified random sample that
  includes authorized cybersecurity and bug-bounty examples.
