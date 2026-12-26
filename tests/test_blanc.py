"""Lightweight unit tests for Blanc-Ai (stdlib unittest + numpy only).

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import ctypes
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
TRAINING_DIR = REPO_ROOT / "training"

for p in (str(REPO_ROOT), str(SRC_DIR), str(TRAINING_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from blanc import Adam, BlancNano, Tokenizer  # noqa: E402
from blanc_ai import BlancAi, load_model  # noqa: E402
import train_xl  # noqa: E402


def _make_tiny_weights(vocab_size=32, d_model=16, layers=2, heads=2, context=12, seed=0):
    rng = np.random.default_rng(seed)
    w = {
        "tok_emb": rng.normal(0, 0.02, (vocab_size, d_model)).astype(np.float32),
        "pos_emb": rng.normal(0, 0.02, (context, d_model)).astype(np.float32),
        "lnf_g": np.ones((d_model,), dtype=np.float32),
        "lnf_b": np.zeros((d_model,), dtype=np.float32),
    }
    for i in range(layers):
        p = f"l{i}."
        w[p + "ln1_g"] = np.ones((d_model,), dtype=np.float32)
        w[p + "ln1_b"] = np.zeros((d_model,), dtype=np.float32)
        for nm in ("wq", "wk", "wv", "wo"):
            w[p + nm] = rng.normal(0, 0.1, (d_model, d_model)).astype(np.float32)
            w[p + "b" + nm[1]] = np.zeros((d_model,), dtype=np.float32)
        w[p + "ln2_g"] = np.ones((d_model,), dtype=np.float32)
        w[p + "ln2_b"] = np.zeros((d_model,), dtype=np.float32)
        w[p + "w1"] = rng.normal(0, 0.1, (d_model, 4 * d_model)).astype(np.float32)
        w[p + "b1"] = np.zeros((4 * d_model,), dtype=np.float32)
        w[p + "w2"] = rng.normal(0, 0.1, (4 * d_model, d_model)).astype(np.float32)
        w[p + "b2"] = np.zeros((d_model,), dtype=np.float32)
    vocab = ["<unk>", "<eos>", "hello", "world", "xss", "?"] + [
        f"tok{i}" for i in range(vocab_size - 6)
    ]
    cfg = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "layers": layers,
        "heads": heads,
        "context_length": context,
    }
    return w, vocab, cfg


class TestBlancAiInference(unittest.TestCase):
    def test_from_files_roundtrip_and_forward_shape(self):
        w, vocab, cfg = _make_tiny_weights()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            np.savez(td / "w.npz", **w)
            (td / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
            (td / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            model = load_model(td / "w.npz", td / "vocab.json", td / "config.json")
            logits = model._forward(model.encode("hello world?"))
            self.assertEqual(logits.shape, (cfg["vocab_size"],))
            self.assertTrue(np.all(np.isfinite(logits)))

    def test_seed_determinism_and_greedy(self):
        w, vocab, cfg = _make_tiny_weights()
        model = BlancAi(w, vocab, cfg)
        a = model.generate("hello", max_new_tokens=6, temperature=0.8, seed=7)
        b = model.generate("hello", max_new_tokens=6, temperature=0.8, seed=7)
        self.assertEqual(a, b)
        g1 = model.generate("hello", max_new_tokens=6, temperature=0.0)
        g2 = model.generate("hello", max_new_tokens=6, temperature=0.0, seed=99)
        self.assertEqual(g1, g2)

    def test_empty_prompt_and_eos_stop(self):
        w, vocab, cfg = _make_tiny_weights()
        model = BlancAi(w, vocab, cfg)
        out = model.generate("", max_new_tokens=4, temperature=0.0)
        self.assertIsInstance(out, str)
        self.assertEqual(model.decode([1, 1]), "")


class TestSrcBlanc(unittest.TestCase):
    def test_tokenizer_build_encode_decode(self):
        tok = Tokenizer.build(["Hello world!", "XSS test?"], max_vocab=20)
        ids = tok.encode("Hello world!")
        self.assertEqual(tok.decode(ids), "hello world!")
        self.assertIn("<unk>", tok.stoi)
        self.assertIn("<eos>", tok.stoi)

    def test_blanc_nano_forward_backward_step(self):
        model = BlancNano(vocab_size=24, d_model=16, n_head=2, n_layer=1, context=8)
        opt = Adam(model.params, lr=1e-3, weight_decay=0.01)
        rng = np.random.default_rng(1)
        idx = rng.integers(0, 24, size=(2, 8))
        tgt = rng.integers(0, 24, size=(2, 8))
        loss = model.loss(idx, tgt)
        self.assertTrue(np.isfinite(float(loss.data)))
        loss.backward()
        opt.step()


class TestTrainXl(unittest.TestCase):
    def test_big_blanc_param_count_and_gradcheck(self):
        rng = np.random.default_rng(0)
        m = train_xl.BigBlanc(vocab=32, d=16, heads=2, layers=2, ctx=10, seed=3)
        self.assertGreater(m.param_count(), 0)
        idx = rng.integers(0, 32, size=(2, 10))
        tgt = rng.integers(0, 32, size=(2, 10))
        tgt[0, :3] = -100
        loss = m.loss_and_backward(idx, tgt)
        self.assertTrue(np.isfinite(loss))
        for name in ("tok_emb", "l0.wq", "l1.w1", "lnf_g", "pos_emb"):
            w = m.w[name]
            pos = tuple(int(rng.integers(0, s)) for s in w.shape)
            orig = w[pos]
            eps = 1e-3
            w[pos] = orig + eps
            lp = m.loss_and_backward(idx, tgt)
            w[pos] = orig - eps
            lm = m.loss_and_backward(idx, tgt)
            w[pos] = orig
            m.loss_and_backward(idx, tgt)
            numeric = (lp - lm) / (2 * eps)
            analytic = float(m.grads[name][pos])
            self.assertAlmostEqual(numeric, analytic, delta=2e-2, msg=f"{name}{pos}")

    def test_eval_masked_finite(self):
        rng = np.random.default_rng(2)
        m = train_xl.BigBlanc(vocab=24, d=16, heads=2, layers=1, ctx=8)
        X = rng.integers(0, 24, size=(4, 8), dtype=np.int32)
        Y = rng.integers(0, 24, size=(4, 8), dtype=np.int32)
        Y[:, :2] = -100
        val = train_xl.eval_masked(m, X, Y, batch=2, rng=rng, batches=3)
        self.assertTrue(np.isfinite(val))
        self.assertGreater(val, 0.0)


class TestSgemmParity(unittest.TestCase):
    def test_sgemm_nn_nt_tn_if_compiler_available(self):
        cc = shutil.which("gcc") or shutil.which("cc")
        if not cc:
            self.skipTest("No C compiler available")
        with tempfile.TemporaryDirectory() as td:
            so = Path(td) / "libsgemm.so"
            cmd = [cc, "-O2", "-fopenmp", "-shared", "-fPIC", str(TRAINING_DIR / "sgemm.c"), "-o", str(so)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                self.skipTest(f"Compiler lacks OpenMP or failed to compile sgemm.c: {res.stderr.strip()[:120]}")
            lib = ctypes.CDLL(str(so))
            fptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
            lib.sgemm.argtypes = [fptr, fptr, fptr] + [ctypes.c_int] * 5
            rng = np.random.default_rng(0)
            M, N, K = 6, 9, 4
            for ta, tb in ((0, 0), (0, 1), (1, 0)):
                A = rng.standard_normal((K, M) if ta else (M, K)).astype(np.float32)
                B = rng.standard_normal((N, K) if tb else (K, N)).astype(np.float32)
                C = np.zeros((M, N), dtype=np.float32)
                lib.sgemm(A, B, C, M, N, K, ta, tb)
                ref = (A.T if ta else A) @ (B.T if tb else B)
                np.testing.assert_allclose(C, ref, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
