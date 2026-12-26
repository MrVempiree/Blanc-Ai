"""Blanc-Ai inference in pure NumPy.

Loads the published weights (blanc_nano.npz) and vocab.json, then
generates text with the same decoder-only Transformer architecture
used in training: 5 layers, 8 heads, d_model 320, context 96,
vocabulary 12,000, tied input/output embedding, ReLU MLP.

Honest note: this is a learning model at step 2,400. Samples are
still weak and often garbled. It is not an expert system.
"""
import json
import math
import re

import numpy as np

TOKEN_RE = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)

DEFAULT_CONFIG = {
    "vocab_size": 12000,
    "d_model": 320,
    "layers": 5,
    "heads": 8,
    "context_length": 96,
}


def _layernorm(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    xhat = (x - mu) / np.sqrt(var + eps)
    return xhat * gamma + beta


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class BlancAi:
    """Blanc-Ai model: load weights + vocab, then generate text."""

    def __init__(self, weights, vocab, config=None):
        self.w = weights
        self.vocab = list(vocab)
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        cfg = dict(DEFAULT_CONFIG)
        if config:
            for key in cfg:
                if key in config:
                    cfg[key] = config[key]
            if "context" in config:
                cfg["context_length"] = config["context"]
        self.config = cfg
        self.context = int(cfg["context_length"])
        self.heads = int(cfg["heads"])
        self.layers = int(cfg["layers"])

    @classmethod
    def from_files(cls, weights_path="blanc_nano.npz", vocab_path="vocab.json",
                   config_path=None):
        """Load Blanc-Ai from a weights .npz, vocab.json and optional config.json."""
        with np.load(weights_path, allow_pickle=False) as data:
            weights = {name: data[name] for name in data.files}
        with open(vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)
        config = None
        if config_path:
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
        return cls(weights, vocab, config)

    def encode(self, text):
        unk = self.stoi.get("<unk>", 0)
        return [self.stoi.get(t, unk) for t in TOKEN_RE.findall(text.lower())]

    def decode(self, ids):
        toks = [self.vocab[i] for i in ids
                if self.vocab[i] not in ("<unk>", "<eos>")]
        text = " ".join(toks)
        text = re.sub(r" ([.,!?;:)\]])", r"\1", text)
        text = re.sub(r"([(\[]) ", r"\1", text)
        text = re.sub(r" / ", "/", text)
        return text

    def _forward(self, ids):
        """ids: list[int] -> logits for the last position, shape [vocab]."""
        w = self.w
        ids = ids[-self.context:]
        t = len(ids)
        d = w["tok_emb"].shape[1]
        h = self.heads
        dh = d // h
        x = w["tok_emb"][ids] + w["pos_emb"][:t]
        mask = np.triu(np.full((t, t), -1e9, dtype=np.float32), k=1)
        for i in range(self.layers):
            p = f"l{i}."
            y = _layernorm(x, w[p + "ln1_g"], w[p + "ln1_b"])
            q = (y @ w[p + "wq"] + w[p + "bq"]).reshape(t, h, dh).transpose(1, 0, 2)
            k = (y @ w[p + "wk"] + w[p + "bk"]).reshape(t, h, dh).transpose(1, 0, 2)
            v = (y @ w[p + "wv"] + w[p + "bv"]).reshape(t, h, dh).transpose(1, 0, 2)
            attn = _softmax(q @ k.transpose(0, 2, 1) / math.sqrt(dh) + mask)
            x = x + (attn @ v).transpose(1, 0, 2).reshape(t, d) @ w[p + "wo"] + w[p + "bo"]
            y = _layernorm(x, w[p + "ln2_g"], w[p + "ln2_b"])
            x = x + np.maximum(y @ w[p + "w1"] + w[p + "b1"], 0) @ w[p + "w2"] + w[p + "b2"]
        x = _layernorm(x, w["lnf_g"], w["lnf_b"])
        return x[-1] @ w["tok_emb"].T

    def generate(self, prompt, max_new_tokens=40, temperature=0.8, seed=3,
                 top_k=None):
        """Generate a continuation for prompt and return decoded new tokens only.

        Unlike ``src.blanc.BlancNano.generate`` (which returns prompt +
        continuation), this method returns only the newly generated text.
        Pass ``seed=None`` for non-deterministic sampling, ``temperature=0``
        for greedy decoding, and ``top_k`` (int > 0) to restrict sampling
        to the top-k highest-probability tokens.

        Samples are still weak at this checkpoint; treat output as a
        learning-model demo, not a reliable answer.
        """
        rng = np.random.default_rng(seed)
        ids = self.encode(prompt)
        if not ids:
            ids = [self.stoi.get("<unk>", 0)]
        prompt_len = len(ids)
        eos = self.stoi.get("<eos>", 1)
        for _ in range(max_new_tokens):
            logits = self._forward(ids)
            if temperature <= 0:
                nxt = int(np.argmax(logits))
            else:
                scaled = logits / temperature
                if top_k is not None and 0 < top_k < len(scaled):
                    cutoff = np.partition(scaled, -top_k)[-top_k]
                    scaled = np.where(scaled >= cutoff, scaled, -1e9)
                probs = _softmax(scaled)
                nxt = int(rng.choice(len(probs), p=probs))
            if nxt == eos:
                break
            ids.append(nxt)
        return self.decode(ids[prompt_len:])


def load_model(weights_path="blanc_nano.npz", vocab_path="vocab.json",
               config_path=None):
    """Convenience loader: returns a ready BlancAi instance."""
    return BlancAi.from_files(weights_path, vocab_path, config_path)
