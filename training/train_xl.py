"""Blanc bada training run — manual backprop numpy, CPU, checkpoint/resume.

Pichla train.py chhote autograd par tha (slow, undertrained).
Ye trainer wahi architecture hai (pre-LN Transformer, tied embedding)
par haath se likha fused backprop hai, isliye tez hai.
Loss sirf assistant ke jawab + <eos> par lagta hai (SFT style),
prompt tokens par compute waste nahi hota.
Har checkpoint par weights + optimizer state + progress save hota hai,
taaki process ruk jaye to --resume se wahi se aage badhe.
"""
import argparse
import ctypes
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SRC_DIR = ROOT.parent / "src"
try:
    from blanc import Tokenizer
except ImportError:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from blanc import Tokenizer

ART = ROOT / "artifacts_xl"
DATA_DIR = ROOT / "data_clean"

# ---- tez sgemm (sgemm.c); na mile to numpy fallback ----
_lib = None


def _load_sgemm(lib_path):
    global _lib
    try:
        lib = ctypes.CDLL(str(lib_path))
        fptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        lib.sgemm.argtypes = [fptr, fptr, fptr] + [ctypes.c_int] * 5
        lib.sgemm_batch.argtypes = ([fptr, fptr, fptr] + [ctypes.c_int] * 6
                                    + [ctypes.c_long] * 3)
        _lib = lib
    except OSError:
        _lib = None


_load_sgemm(ROOT / "artifacts" / "libsgemm.so")


def _atomic_write_text(path, text, encoding="utf-8"):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)


def _atomic_savez(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def mm(A, B, transa=False, transb=False):
    """2D float32 matmul. transa: A stored [K,M]; transb: B stored [N,K]."""
    A = np.ascontiguousarray(A, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.float32)
    M = A.shape[1] if transa else A.shape[0]
    K = A.shape[0] if transa else A.shape[1]
    N = B.shape[0] if transb else B.shape[1]
    if _lib is None:
        a = A.T if transa else A
        b = B.T if transb else B
        return a @ b
    C = np.empty((M, N), dtype=np.float32)
    _lib.sgemm(A, B, C, M, N, K, int(transa), int(transb))
    return C


def mm_batch(A, B, transa=False, transb=False):
    """3D [batch,*,*] float32 batched matmul, transa/transb mm jaisa."""
    A = np.ascontiguousarray(A, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.float32)
    batch = A.shape[0]
    M = A.shape[2] if transa else A.shape[1]
    K = A.shape[1] if transa else A.shape[2]
    N = B.shape[1] if transb else B.shape[2]
    if _lib is None:
        a = A.transpose(0, 2, 1) if transa else A
        b = B.transpose(0, 2, 1) if transb else B
        return a @ b
    C = np.empty((batch, M, N), dtype=np.float32)
    _lib.sgemm_batch(A, B, C, batch, M, N, K, int(transa), int(transb),
                     A[0].size, B[0].size, C[0].size)
    return C


def mm3(A3, W, transb=False):
    """[B,T,d] @ [d,*] -> [B,T,*] (transb: W stored [*,d])."""
    B, T, d = A3.shape
    out = mm(A3.reshape(B * T, d), W, transb=transb)
    return out.reshape(B, T, out.shape[1])


# ---------------- data ----------------
def load_rows(name, data_dir=None):
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    rows = []
    with (base / name).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            user = next(m["content"] for m in row["messages"] if m["role"] == "user")
            asst = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
            rows.append((user, asst))
    return rows


def encode_rows(rows, tok, ctx):
    """Har example: ids [ctx] padded, target mask sirf jawab+eos par."""
    eos = tok.stoi["<eos>"]
    n = len(rows)
    X = np.zeros((n, ctx), dtype=np.int32)
    Y = np.full((n, ctx), -100, dtype=np.int32)
    total_tok = 0
    target_tok = 0
    for i, (user, asst) in enumerate(rows):
        prompt = tok.encode(f"user: {user} blanc:")
        answer = tok.encode(asst) + [eos]
        ids = (prompt + answer)[: ctx + 1]
        plen = min(len(prompt), len(ids))
        inp = ids[:-1] if len(ids) > 1 else ids
        tgt = ids[1:] if len(ids) > 1 else []
        L = min(len(inp), ctx)
        X[i, :L] = inp[:L]
        for j in range(min(len(tgt), ctx)):
            if j + 1 >= plen:  # target position jawab ke andar hai
                Y[i, j] = tgt[j]
                target_tok += 1
        total_tok += len(ids)
    return X, Y, total_tok, target_tok


def iter_rows(name, data_dir=None):
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    with (base / name).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            user = next(m["content"] for m in row["messages"] if m["role"] == "user")
            asst = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
            yield user, asst

def count_lines(name, data_dir=None):
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    n=0
    with (base / name).open(encoding="utf-8") as f:
        for _ in f: n+=1
    return n

def encode_stream(name, tok, ctx, n, data_dir=None):
    eos = tok.stoi["<eos>"]
    X = np.zeros((n, ctx), dtype=np.int32)
    Y = np.full((n, ctx), -100, dtype=np.int32)
    total_tok=target_tok=0
    for i,(user,asst) in enumerate(iter_rows(name, data_dir=data_dir)):
        prompt = tok.encode(f"user: {user} blanc:")
        answer = tok.encode(asst) + [eos]
        ids = (prompt + answer)[: ctx + 1]
        plen = min(len(prompt), len(ids))
        inp = ids[:-1] if len(ids) > 1 else ids
        tgt = ids[1:] if len(ids) > 1 else []
        L = min(len(inp), ctx)
        X[i, :L] = inp[:L]
        for j in range(min(len(tgt), ctx)):
            if j + 1 >= plen:
                Y[i, j] = tgt[j]; target_tok += 1
        total_tok += len(ids)
    return X, Y, total_tok, target_tok


# ---------------- model (manual backprop) ----------------
class BigBlanc:
    def __init__(self, vocab, d=160, heads=4, layers=4, ctx=96, seed=7):
        rng = np.random.default_rng(seed)
        self.V, self.d, self.H, self.L, self.ctx = vocab, d, heads, layers, ctx
        self.dh = d // heads
        self.w = {}

        def p(name, shape, scale=None):
            scale = scale or math.sqrt(2.0 / shape[0])
            self.w[name] = rng.normal(0, scale, shape).astype(np.float32)

        def ones(name, shape):
            self.w[name] = np.ones(shape, dtype=np.float32)

        def zeros(name, shape):
            self.w[name] = np.zeros(shape, dtype=np.float32)

        p("tok_emb", (vocab, d), 0.02)
        p("pos_emb", (ctx, d), 0.02)
        for i in range(layers):
            ones(f"l{i}.ln1_g", (d,)); zeros(f"l{i}.ln1_b", (d,))
            for nm in ("wq", "wk", "wv", "wo"):
                p(f"l{i}.{nm}", (d, d)); zeros(f"l{i}.b{nm[1]}", (d,))
            ones(f"l{i}.ln2_g", (d,)); zeros(f"l{i}.ln2_b", (d,))
            p(f"l{i}.w1", (d, 4 * d)); zeros(f"l{i}.b1", (4 * d,))
            p(f"l{i}.w2", (4 * d, d)); zeros(f"l{i}.b2", (d,))
        ones("lnf_g", (d,)); zeros("lnf_b", (d,))
        self.grads = {k: np.zeros_like(v) for k, v in self.w.items()}

    def param_count(self):
        return int(sum(v.size for v in self.w.values()))

    # ---- primitives ----
    @staticmethod
    def _ln(x, g, b, eps=1e-5):
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        std = np.sqrt(var + eps)
        xhat = (x - mu) / std
        return xhat * g + b, (xhat, std, g)

    @staticmethod
    def _ln_bwd(dout, cache):
        xhat, std, g = cache
        n = dout.shape[-1]
        dg = (dout * xhat).reshape(-1, n).sum(0)
        db = dout.reshape(-1, n).sum(0)
        dxhat = dout * g
        dx = (1.0 / (n * std)) * (
            n * dxhat
            - dxhat.sum(-1, keepdims=True)
            - xhat * (dxhat * xhat).sum(-1, keepdims=True)
        )
        return dx, dg, db

    def forward(self, idx, train=False):
        """idx [B,T] -> logits [B,T,V]; train=True par cache return."""
        w, d, H, dh = self.w, self.d, self.H, self.dh
        B, T = idx.shape
        x = w["tok_emb"][idx] + w["pos_emb"][:T]
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        caches = []
        for i in range(self.L):
            c = {}
            h, c["ln1"] = self._ln(x, w[f"l{i}.ln1_g"], w[f"l{i}.ln1_b"])
            c["h1"] = h
            q = (mm3(h, w[f"l{i}.wq"]) + w[f"l{i}.bq"]).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            k = (mm3(h, w[f"l{i}.wk"]) + w[f"l{i}.bk"]).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            v = (mm3(h, w[f"l{i}.wv"]) + w[f"l{i}.bv"]).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            q3 = np.ascontiguousarray(q).reshape(B * H, T, dh)
            k3 = np.ascontiguousarray(k).reshape(B * H, T, dh)
            v3 = np.ascontiguousarray(v).reshape(B * H, T, dh)
            scores = mm_batch(q3, k3, transb=True).reshape(B, H, T, T) * (1.0 / math.sqrt(dh)) + mask
            scores = scores - scores.max(-1, keepdims=True)
            e = np.exp(scores)
            attn = e / e.sum(-1, keepdims=True)
            att_out = mm_batch(attn.reshape(B * H, T, T), v3).reshape(B, H, T, dh).transpose(0, 2, 1, 3).reshape(B, T, d)
            c.update(q=q3, k=k3, v=v3, attn=attn, att_out=att_out)
            x = x + mm3(att_out, w[f"l{i}.wo"]) + w[f"l{i}.bo"]
            h2, c["ln2"] = self._ln(x, w[f"l{i}.ln2_g"], w[f"l{i}.ln2_b"])
            c["h2"] = h2
            pre = mm3(h2, w[f"l{i}.w1"]) + w[f"l{i}.b1"]
            act = np.maximum(pre, 0)
            c.update(pre=pre, act=act)
            x = x + mm3(act, w[f"l{i}.w2"]) + w[f"l{i}.b2"]
            caches.append(c)
        xf, lnf_cache = self._ln(x, w["lnf_g"], w["lnf_b"])
        if train:
            # training me logits sirf valid (jawab) positions par chahiye,
            # poori [B*T, V] matrix banana compute waste hai
            return xf, (idx, caches, xf, lnf_cache)
        return mm3(xf, w["tok_emb"], transb=True)

    def loss_and_backward(self, idx, targets):
        """targets [B,T] with -100 mask. Returns mean masked CE loss."""
        w, d, H, dh = self.w, self.d, self.H, self.dh
        B, T = idx.shape
        xf, (idx_c, caches, xf_c, lnf_cache) = self.forward(idx, train=True)
        flat_tgt = targets.reshape(-1)
        valid = flat_tgt >= 0
        xf_flat = xf.reshape(B * T, d)
        xf_valid = np.ascontiguousarray(xf_flat[valid])
        tv = flat_tgt[valid]
        n = len(tv)
        for k in self.grads:
            self.grads[k][:] = 0
        if n == 0:
            # All target positions are masked (-100); avoid 0/0 NaN.
            return 0.0
        lv = mm(xf_valid, w["tok_emb"], transb=True)
        lv = lv - lv.max(-1, keepdims=True)
        e = np.exp(lv)
        probs = e / e.sum(-1, keepdims=True)
        loss = -np.log(probs[np.arange(n), tv] + 1e-9).mean()

        g = probs
        g[np.arange(n), tv] -= 1.0
        g /= n
        # tied head, sirf valid rows par
        self.grads["tok_emb"] += mm(g, xf_valid, transa=True)
        dxf_flat = np.zeros((B * T, d), dtype=np.float32)
        dxf_flat[valid] = mm(g, w["tok_emb"])
        dxf = dxf_flat.reshape(B, T, d)
        dx, dg, db = self._ln_bwd(dxf, lnf_cache)
        self.grads["lnf_g"] += dg
        self.grads["lnf_b"] += db

        for i in reversed(range(self.L)):
            c = caches[i]
            # MLP branch: x_out = x_mid + act@w2 + b2
            dact = mm3(dx, w[f"l{i}.w2"], transb=True)
            self.grads[f"l{i}.w2"] += mm(c["act"].reshape(-1, 4 * d), dx.reshape(-1, d), transa=True)
            self.grads[f"l{i}.b2"] += dx.reshape(-1, d).sum(0)
            dpre = dact * (c["pre"] > 0)
            dh2 = mm3(dpre, w[f"l{i}.w1"], transb=True)
            self.grads[f"l{i}.w1"] += mm(c["h2"].reshape(-1, d), dpre.reshape(-1, 4 * d), transa=True)
            self.grads[f"l{i}.b1"] += dpre.reshape(-1, 4 * d).sum(0)
            dx_mid, dg, db = self._ln_bwd(dh2, c["ln2"])
            self.grads[f"l{i}.ln2_g"] += dg
            self.grads[f"l{i}.ln2_b"] += db
            dx = dx + dx_mid
            # attention branch: x_mid = x_in + att_out@wo + bo
            datt_out = mm3(dx, w[f"l{i}.wo"], transb=True)
            self.grads[f"l{i}.wo"] += mm(c["att_out"].reshape(-1, d), dx.reshape(-1, d), transa=True)
            self.grads[f"l{i}.bo"] += dx.reshape(-1, d).sum(0)
            datt = np.ascontiguousarray(
                datt_out.reshape(B, T, H, dh).transpose(0, 2, 1, 3)).reshape(B * H, T, dh)
            attn, q, k, v = c["attn"].reshape(B * H, T, T), c["q"], c["k"], c["v"]
            dattn = mm_batch(datt, v, transb=True)
            dv = mm_batch(attn, datt, transa=True)
            # softmax backward
            dot = (dattn * attn).sum(-1, keepdims=True)
            dscores = attn * (dattn - dot) * (1.0 / math.sqrt(dh))
            dq = mm_batch(dscores, k)
            dk = mm_batch(dscores, q, transa=True)
            dq = dq.reshape(B, H, T, dh).transpose(0, 2, 1, 3).reshape(B, T, d)
            dk = dk.reshape(B, H, T, dh).transpose(0, 2, 1, 3).reshape(B, T, d)
            dv = dv.reshape(B, H, T, dh).transpose(0, 2, 1, 3).reshape(B, T, d)
            dh1 = (mm3(dq, w[f"l{i}.wq"], transb=True)
                   + mm3(dk, w[f"l{i}.wk"], transb=True)
                   + mm3(dv, w[f"l{i}.wv"], transb=True))
            h1 = c["h1"].reshape(-1, d)
            self.grads[f"l{i}.wq"] += mm(h1, dq.reshape(-1, d), transa=True)
            self.grads[f"l{i}.wk"] += mm(h1, dk.reshape(-1, d), transa=True)
            self.grads[f"l{i}.wv"] += mm(h1, dv.reshape(-1, d), transa=True)
            self.grads[f"l{i}.bq"] += dq.reshape(-1, d).sum(0)
            self.grads[f"l{i}.bk"] += dk.reshape(-1, d).sum(0)
            self.grads[f"l{i}.bv"] += dv.reshape(-1, d).sum(0)
            dx_in, dg, db = self._ln_bwd(dh1, c["ln1"])
            self.grads[f"l{i}.ln1_g"] += dg
            self.grads[f"l{i}.ln1_b"] += db
            dx = dx + dx_in

        np.add.at(self.grads["tok_emb"], idx_c, dx)
        self.grads["pos_emb"][:T] += dx.sum(0)
        return float(loss)

    def generate(self, tok, prompt, max_new=45, temperature=0.7, seed=5):
        rng = np.random.default_rng(seed)
        ids = tok.encode(prompt)
        eos = tok.stoi["<eos>"]
        for _ in range(max_new):
            window = np.array([ids[-self.ctx:]])
            logits = self.forward(window)[0, -1]
            probs = np.exp((logits - logits.max()) / max(temperature, 1e-6))
            probs = probs / probs.sum()
            nxt = int(rng.choice(len(probs), p=probs))
            if nxt == eos:
                break
            ids.append(nxt)
        return tok.decode(ids)


class AdamState:
    def __init__(self, weights, lr=2e-3, wd=0.01):
        self.m = {k: np.zeros_like(v) for k, v in weights.items()}
        self.v = {k: np.zeros_like(v) for k, v in weights.items()}
        self.t = 0
        self.lr = lr
        self.wd = wd

    def step(self, weights, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.95, 1e-8
        for k, p in weights.items():
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            # Decoupled AdamW: only decay 2D non-embedding matrices (skip LayerNorm, biases, embeddings).
            if self.wd > 0 and p.ndim >= 2 and k not in ("tok_emb", "pos_emb"):
                p *= (1.0 - self.lr * self.wd)
            p -= self.lr * (mhat / (np.sqrt(vhat) + eps))


PROMPTS = [
    "user: tum kaun ho bhai? blanc:",
    "user: xss kya hota hai? blanc:",
    "user: bug report kaise likhu? blanc:",
    "user: what is sql injection? blanc:",
    "user: idor kya hota hai bhai? blanc:",
    "user: company ne bounty mana kar diya, ab kya? blanc:",
    "user: profiler bug report karu kya? blanc:",
    "user: python me list reverse kaise karu? blanc:",
]


def eval_masked(model, X, Y, batch, rng, batches=30):
    losses = []
    for _ in range(batches):
        idx = rng.integers(0, len(X), size=batch)
        tt = Y[idx].reshape(-1)
        valid = tt >= 0
        if not np.any(valid):
            continue
        xf, _ = model.forward(X[idx], train=True)
        xf_valid = np.ascontiguousarray(xf.reshape(-1, model.d)[valid])
        lv = mm(xf_valid, model.w["tok_emb"], transb=True)
        lv = lv - lv.max(-1, keepdims=True)
        e = np.exp(lv)
        probs = e / e.sum(-1, keepdims=True)
        tv = tt[valid]
        losses.append(-np.log(probs[np.arange(len(tv)), tv] + 1e-9).mean())
    if not losses:
        return float("nan")
    return float(np.mean(losses))


def save_checkpoint(model, opt, step, losses, config, path):
    data = {f"w::{k}": v for k, v in model.w.items()}
    data.update({f"m::{k}": v for k, v in opt.m.items()})
    data.update({f"v::{k}": v for k, v in opt.v.items()})
    data["meta"] = np.array([json.dumps({
        "step": step, "adam_t": opt.t, "losses_tail": losses[-200:],
        "config": config,
    })])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--d-model", type=int, default=160)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--context", type=int, default=96)
    ap.add_argument("--vocab-cap", type=int, default=6000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--time-budget-min", type=float, default=0,
                    help="0 = koi budget nahi; warna itne minute baad saaf ruk jao")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR,
                    help="Directory containing blanc_train_clean.jsonl / blanc_test_clean.jsonl")
    ap.add_argument("--art-dir", type=Path, default=ART,
                    help="Directory for checkpoints, vocab.json, and metrics.json")
    ap.add_argument("--sgemm-lib", type=Path, default=ROOT / "artifacts" / "libsgemm.so",
                    help="Optional path to compiled libsgemm.so")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gradcheck", action="store_true")
    args = ap.parse_args()
    _load_sgemm(args.sgemm_lib)
    art_dir = args.art_dir
    data_dir = args.data_dir

    if args.gradcheck:
        rng = np.random.default_rng(0)
        m = BigBlanc(vocab=50, d=16, heads=2, layers=2, ctx=12)
        idx = rng.integers(0, 50, size=(3, 12))
        tgt = rng.integers(0, 50, size=(3, 12))
        tgt[0, :4] = -100
        loss = m.loss_and_backward(idx, tgt)
        print("loss", loss)
        for name in ["tok_emb", "l0.wq", "l1.w1", "lnf_g", "pos_emb"]:
            w = m.w[name]
            pos = tuple(rng.integers(0, s) for s in w.shape)
            orig = w[pos]
            eps = 1e-3
            w[pos] = orig + eps
            lp = m.loss_and_backward(idx, tgt)
            w[pos] = orig - eps
            lm = m.loss_and_backward(idx, tgt)
            w[pos] = orig
            m.loss_and_backward(idx, tgt)
            numeric = (lp - lm) / (2 * eps)
            analytic = m.grads[name][pos]
            print(f"{name}{pos} numeric={numeric:.5f} analytic={analytic:.5f}")
        return

    art_dir.mkdir(parents=True, exist_ok=True)
    n_train = count_lines("blanc_train_clean.jsonl", data_dir=data_dir)
    n_test = count_lines("blanc_test_clean.jsonl", data_dir=data_dir)
    vocab_path = art_dir / "vocab.json"
    if args.resume and vocab_path.exists():
        # Resume par vocab freeze: naya merge token IDs badal dega aur
        # checkpoint ki seekhi hui embeddings toot jayengi. Purana vocab
        # rakho, naye shabd <unk> honge — ye seema report me saaf hai.
        tok = Tokenizer(json.loads(vocab_path.read_text(encoding="utf-8")))
        print(f"vocab frozen from {vocab_path} size={len(tok.vocab)}", flush=True)
    else:
        tok = Tokenizer.build((f"user: {u} blanc: {a}" for u, a in iter_rows("blanc_train_clean.jsonl", data_dir=data_dir)), max_vocab=args.vocab_cap)
        gc.collect()
    print(f"train examples={n_train} test examples={n_test} vocab={len(tok.vocab)}", flush=True)
    X, Y, total_tok, target_tok = encode_stream("blanc_train_clean.jsonl", tok, args.context, n_train, data_dir=data_dir)
    Xt, Yt, _, _ = encode_stream("blanc_test_clean.jsonl", tok, args.context, n_test, data_dir=data_dir)
    gc.collect()
    print(f"train tokens={total_tok} target(answer) tokens={target_tok}", flush=True)

    config = {"d_model": args.d_model, "layers": args.layers, "heads": args.heads,
              "context": args.context, "vocab_cap": args.vocab_cap, "lr": args.lr,
              "batch": args.batch, "steps_planned": args.steps}
    model = BigBlanc(vocab=len(tok.vocab), d=args.d_model, heads=args.heads,
                     layers=args.layers, ctx=args.context)
    opt = AdamState(model.w, lr=args.lr)
    print(f"params={model.param_count():,}", flush=True)

    ckpt_path = art_dir / "checkpoint_full.npz"
    start_step = 0
    losses = []
    if args.resume and ckpt_path.exists():
        z = np.load(ckpt_path, allow_pickle=False)
        meta = json.loads(str(z["meta"][0]))
        for k in model.w:
            model.w[k][:] = z[f"w::{k}"]
            opt.m[k][:] = z[f"m::{k}"]
            opt.v[k][:] = z[f"v::{k}"]
        opt.t = meta["adam_t"]
        start_step = meta["step"]
        losses = list(meta.get("losses_tail", []))
        print(f"resume step={start_step}", flush=True)

    rng = np.random.default_rng(11 + start_step)
    eval_rng = np.random.default_rng(99)
    progress = []
    if (art_dir / "train_progress.json").exists() and args.resume:
        progress = json.loads((art_dir / "train_progress.json").read_text(encoding="utf-8"))

    t_start = time.time()
    step = start_step
    stopped_early = False
    while step < args.steps:
        step += 1
        # lr: warmup + cosine
        if step <= args.warmup:
            opt.lr = args.lr * step / args.warmup
        else:
            frac = (step - args.warmup) / max(1, args.steps - args.warmup)
            opt.lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        idx = rng.integers(0, len(X), size=args.batch)
        if not np.any(Y[idx] >= 0):
            continue
        loss = model.loss_and_backward(X[idx], Y[idx])
        total = math.sqrt(sum(float((g ** 2).sum()) for g in model.grads.values()))
        if total > 1.0:
            for g in model.grads.values():
                g *= 1.0 / total
        opt.step(model.w, model.grads)
        losses.append(loss)

        if step % 50 == 0 or step == start_step + 1:
            elapsed = time.time() - t_start
            print(f"step {step}/{args.steps} loss50 {np.mean(losses[-50:]):.4f} "
                  f"lr {opt.lr:.5f} elapsed {elapsed:.0f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            test_loss = eval_masked(model, Xt, Yt, args.batch, eval_rng)
            elapsed = time.time() - t_start
            entry = {"step": step, "train_loss50": round(float(np.mean(losses[-50:])), 4),
                     "test_loss_masked": round(test_loss, 4),
                     "elapsed_sec": round(elapsed, 1)}
            progress.append(entry)
            _atomic_write_text(
                art_dir / "train_progress.json", json.dumps(progress, indent=2))
            print(f"  eval step {step}: test_loss_masked {test_loss:.4f}", flush=True)

        if step % args.checkpoint_every == 0 or step == args.steps:
            save_checkpoint(model, opt, step, losses, config, ckpt_path)
            _atomic_savez(art_dir / "blanc_nano.npz", **model.w)
            _atomic_write_text(
                art_dir / "vocab.json", json.dumps(tok.vocab, ensure_ascii=False))

        if args.time_budget_min and (time.time() - t_start) > args.time_budget_min * 60:
            print(f"time budget {args.time_budget_min} min poora, step {step} par ruk raha hoon", flush=True)
            save_checkpoint(model, opt, step, losses, config, ckpt_path)
            stopped_early = True
            break

    elapsed = time.time() - t_start
    test_loss = eval_masked(model, Xt, Yt, args.batch, eval_rng, batches=60)
    samples = []
    for p in PROMPTS:
        out = model.generate(tok, p, max_new=45, temperature=0.7, seed=5)
        samples.append({"prompt": p, "output": out})
        print(f"\nPROMPT: {p}\nOUTPUT: {out}", flush=True)

    _atomic_savez(art_dir / "blanc_nano.npz", **model.w)
    _atomic_write_text(art_dir / "vocab.json", json.dumps(tok.vocab, ensure_ascii=False))
    save_checkpoint(model, opt, step, losses, config, ckpt_path)
    metrics = {
        "examples": n_train,
        "test_examples": n_test,
        "vocab": len(tok.vocab),
        "tokens": int(total_tok),
        "target_tokens": int(target_tok),
        "params": model.param_count(),
        "steps": step,
        "steps_planned": args.steps,
        "stopped_early_time_budget": stopped_early,
        "batch": args.batch,
        "train_seconds_this_run": round(elapsed, 1),
        "loss_first50": round(float(np.mean(losses[:50])), 4) if losses else None,
        "loss_last50": round(float(np.mean(losses[-50:])), 4) if losses else None,
        "test_loss_masked": round(test_loss, 4),
        "loss_note": "masked SFT loss: sirf assistant jawab+eos tokens par; "
                     "purane unmasked stream loss se seedha compare nahi hota",
        "config": config,
        "progress": progress,
        "samples": samples,
        "resumed_from_step": start_step,
        "vocab_frozen_on_resume": bool(args.resume),
        "examples_seen_this_run": (step - start_step) * args.batch,
        "epochs_this_run_approx": round(
            (step - start_step) * args.batch / max(1, n_train), 4),
    }
    _atomic_write_text(
        art_dir / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nDONE step={step} params={model.param_count():,} "
          f"loss_last50={metrics['loss_last50']} test_loss_masked={test_loss:.4f} "
          f"time={elapsed:.0f}s", flush=True)


if __name__ == "__main__":
    main()
