"""Diagnostic script to inspect Blanc-Ai JSONL datasets and tokenizer health.

Measures:
- Example counts, language & category distribution
- Prompt / answer / total token lengths and truncation rate at --context
- Out-of-vocabulary (<unk>) rate against --vocab
- Underscore deletion and Unicode combining-mark-only tokens in vocab

Does NOT modify any dataset or checkpoint files.
"""
import argparse
import collections
import json
import re
import unicodedata
from pathlib import Path

LEGACY_TOKEN_RE = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)


def inspect_vocab(vocab_path):
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    non_ascii = [t for t in vocab if any(ord(c) > 127 for c in t)]
    combining_only = [
        t for t in vocab if all(unicodedata.category(c).startswith("M") for c in t)
    ]
    return vocab, {
        "vocab_size": len(vocab),
        "unique_tokens": len(set(vocab)),
        "has_unk": "<unk>" in vocab,
        "has_eos": "<eos>" in vocab,
        "non_ascii_tokens": len(non_ascii),
        "combining_mark_only_tokens": len(combining_only),
        "combining_mark_examples": combining_only[:15],
    }


def inspect_dataset(jsonl_path, vocab=None, context=96):
    stoi = {t: i for i, t in enumerate(vocab)} if vocab else {}
    langs = collections.Counter()
    cats = collections.Counter()
    sys_msgs = set()
    prompt_lens = []
    ans_lens = []
    total_lens = []
    unk_tokens = 0
    total_tokens = 0
    rows_with_underscores = 0
    n_rows = 0

    with Path(jsonl_path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_rows += 1
            row = json.loads(line)
            langs[row.get("lang")] += 1
            cats[row.get("category")] += 1
            msgs = row.get("messages", [])
            sys_m = next((m["content"] for m in msgs if m["role"] == "system"), None)
            if sys_m is not None:
                sys_msgs.add(sys_m)
            user = next((m["content"] for m in msgs if m["role"] == "user"), "")
            asst = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
            if "_" in user or "_" in asst:
                rows_with_underscores += 1
            ptoks = LEGACY_TOKEN_RE.findall(f"user: {user} blanc:".lower())
            atoks = LEGACY_TOKEN_RE.findall(asst.lower())
            prompt_lens.append(len(ptoks))
            ans_lens.append(len(atoks) + 1)
            total_lens.append(len(ptoks) + len(atoks) + 1)
            if stoi:
                all_toks = ptoks + atoks
                total_tokens += len(all_toks)
                unk_tokens += sum(1 for t in all_toks if t not in stoi)

    truncated = sum(1 for x in total_lens if x > context + 1)
    zero_answer = sum(1 for x in prompt_lens if x >= context)
    report = {
        "rows": n_rows,
        "languages": dict(langs.most_common()),
        "top_categories": dict(cats.most_common(15)),
        "unique_system_messages": len(sys_msgs),
        "rows_with_underscores_lost_by_legacy_regex": rows_with_underscores,
        "context": context,
        "prompt_len_min_med_max": (
            [min(prompt_lens), sorted(prompt_lens)[n_rows // 2], max(prompt_lens)]
            if n_rows else None
        ),
        "answer_len_min_med_max": (
            [min(ans_lens), sorted(ans_lens)[n_rows // 2], max(ans_lens)]
            if n_rows else None
        ),
        "truncated_gt_context_plus_1": truncated,
        "truncated_pct": round(100.0 * truncated / max(1, n_rows), 2),
        "prompt_ge_context_zero_answer": zero_answer,
    }
    if stoi and total_tokens:
        report["unk_tokens"] = unk_tokens
        report["total_tokens"] = total_tokens
        report["unk_pct"] = round(100.0 * unk_tokens / total_tokens, 2)
    return report


def main():
    ap = argparse.ArgumentParser(description="Inspect Blanc-Ai dataset & vocab health")
    ap.add_argument("--data", default="data/dataset_sample.jsonl", help="Path to JSONL dataset")
    ap.add_argument("--vocab", default="vocab.json", help="Path to vocab.json (optional)")
    ap.add_argument("--context", type=int, default=96, help="Context length to check truncation against")
    args = ap.parse_args()

    out = {}
    vocab = None
    if args.vocab and Path(args.vocab).exists():
        vocab, out["vocab"] = inspect_vocab(args.vocab)
    out["dataset"] = inspect_dataset(args.data, vocab=vocab, context=args.context)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
