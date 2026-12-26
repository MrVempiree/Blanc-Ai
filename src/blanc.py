"""Blanc nano Transformer — scratch se, sirf numpy.
Chhota autograd engine + multi-head attention + MLP + Adam.
CPU par chalta hai, seekhne ke liye bana hai."""
import math
import re
import numpy as np


# ---------- Tiny autograd ----------
def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    def __init__(self, data, parents=(), backward=None, name=""):
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data)
        self.parents = parents
        self._backward = backward or (lambda: None)
        self.name = name

    @property
    def shape(self):
        return self.data.shape

    def backward(self):
        topo, seen = [], set()

        def build(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t.parents:
                build(p)
            topo.append(t)

        build(self)
        self.grad = np.ones_like(self.data)
        for t in reversed(topo):
            t._backward()

    def __add__(self, other):
        if isinstance(other, (int, float)):
            out = Tensor(self.data + other, (self,))

            def bw():
                self.grad += _unbroadcast(out.grad, self.shape)
            out._backward = bw
            return out
        out = Tensor(self.data + other.data, (self, other))

        def bw():
            self.grad += _unbroadcast(out.grad, self.shape)
            other.grad += _unbroadcast(out.grad, other.shape)
        out._backward = bw
        return out

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            out = Tensor(self.data * other, (self,))

            def bw():
                self.grad += out.grad * other
            out._backward = bw
            return out
        out = Tensor(self.data * other.data, (self, other))

        def bw():
            self.grad += _unbroadcast(out.grad * other.data, self.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.shape)
        out._backward = bw
        return out

    __rmul__ = __mul__

    def matmul(self, other):
        out = Tensor(np.matmul(self.data, other.data), (self, other))

        def bw():
            self.grad += _unbroadcast(
                np.matmul(out.grad, np.swapaxes(other.data, -1, -2)), self.shape)
            other.grad += _unbroadcast(
                np.matmul(np.swapaxes(self.data, -1, -2), out.grad), other.shape)
        out._backward = bw
        return out

    __matmul__ = matmul

    def transpose(self, axes):
        out = Tensor(np.transpose(self.data, axes), (self,))
        inv = np.argsort(axes)

        def bw():
            self.grad += np.transpose(out.grad, inv)
        out._backward = bw
        return out

    def reshape(self, shape):
        out = Tensor(self.data.reshape(shape), (self,))

        def bw():
            self.grad += out.grad.reshape(self.shape)
        out._backward = bw
        return out

    def relu(self):
        mask = self.data > 0
        out = Tensor(self.data * mask, (self,))

        def bw():
            self.grad += out.grad * mask
        out._backward = bw
        return out

    def softmax(self):
        x = self.data - self.data.max(axis=-1, keepdims=True)
        e = np.exp(x)
        s = e / e.sum(axis=-1, keepdims=True)
        out = Tensor(s, (self,))

        def bw():
            dot = (out.grad * s).sum(axis=-1, keepdims=True)
            self.grad += s * (out.grad - dot)
        out._backward = bw
        return out

    def layernorm(self, gamma, beta, eps=1e-5):
        x = self.data
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        std = np.sqrt(var + eps)
        xhat = (x - mu) / std
        out = Tensor(xhat * gamma.data + beta.data, (self, gamma, beta))
        n = x.shape[-1]

        def bw():
            g = out.grad
            gamma.grad += _unbroadcast(g * xhat, gamma.shape)
            beta.grad += _unbroadcast(g, beta.shape)
            dxhat = g * gamma.data
            dx = (1.0 / (n * std)) * (
                n * dxhat
                - dxhat.sum(axis=-1, keepdims=True)
                - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True)
            )
            self.grad += dx
        out._backward = bw
        return out


def embedding(weight, indices):
    out = Tensor(weight.data[indices], (weight,))

    def bw():
        np.add.at(weight.grad, indices, out.grad)
    out._backward = bw
    return out


def cross_entropy(logits, targets):
    """logits [N, V], targets [N] -> scalar mean loss."""
    x = logits.data - logits.data.max(axis=-1, keepdims=True)
    e = np.exp(x)
    p = e / e.sum(axis=-1, keepdims=True)
    n = len(targets)
    loss = -np.log(p[np.arange(n), targets] + 1e-9).mean()
    out = Tensor(np.array(loss, dtype=np.float32), (logits,))

    def bw():
        g = p.copy()
        g[np.arange(n), targets] -= 1.0
        logits.grad += g / n * out.grad
    out._backward = bw
    return out


# ---------- Tokenizer ----------
TOKEN_RE = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)


class Tokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.stoi = {t: i for i, t in enumerate(vocab)}

    @classmethod
    def build(cls, texts, max_vocab=None, min_count=1):
        from collections import Counter
        counts = Counter()
        for t in texts:
            counts.update(TOKEN_RE.findall(t.lower()))
        words = [w for w, c in counts.items() if c >= min_count]
        if max_vocab:
            words = sorted(words, key=lambda w: (-counts[w], w))[:max_vocab - 2]
        vocab = ["<unk>", "<eos>"] + sorted(words)
        return cls(vocab)

    def encode(self, text):
        unk = self.stoi["<unk>"]
        return [self.stoi.get(t, unk) for t in TOKEN_RE.findall(text.lower())]

    def decode(self, ids):
        toks = [self.vocab[i] for i in ids if self.vocab[i] not in ("<unk>", "<eos>")]
        text = " ".join(toks)
        return re.sub(r" ([.,!?;:])", r"\1", text)


# ---------- Model ----------
class BlancNano:
    def __init__(self, vocab_size, d_model=64, n_head=4, n_layer=2, context=48, seed=7):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_head = n_head
        self.n_layer = n_layer
        self.context = context
        self.params = []

        def param(shape, scale=None, name=""):
            scale = scale or math.sqrt(2.0 / shape[0])
            t = Tensor(rng.normal(0, scale, shape).astype(np.float32), name=name)
            self.params.append(t)
            return t

        def ones(shape, name=""):
            t = Tensor(np.ones(shape, dtype=np.float32), name=name)
            self.params.append(t)
            return t

        def zeros(shape, name=""):
            t = Tensor(np.zeros(shape, dtype=np.float32), name=name)
            self.params.append(t)
            return t

        self.tok_emb = param((vocab_size, d_model), scale=0.02, name="tok_emb")
        self.pos_emb = param((context, d_model), scale=0.02, name="pos_emb")
        self.layers = []
        for i in range(n_layer):
            layer = {
                "ln1_g": ones((d_model,), f"l{i}.ln1_g"), "ln1_b": zeros((d_model,), f"l{i}.ln1_b"),
                "wq": param((d_model, d_model), name=f"l{i}.wq"), "bq": zeros((d_model,), f"l{i}.bq"),
                "wk": param((d_model, d_model), name=f"l{i}.wk"), "bk": zeros((d_model,), f"l{i}.bk"),
                "wv": param((d_model, d_model), name=f"l{i}.wv"), "bv": zeros((d_model,), f"l{i}.bv"),
                "wo": param((d_model, d_model), name=f"l{i}.wo"), "bo": zeros((d_model,), f"l{i}.bo"),
                "ln2_g": ones((d_model,), f"l{i}.ln2_g"), "ln2_b": zeros((d_model,), f"l{i}.ln2_b"),
                "w1": param((d_model, 4 * d_model), name=f"l{i}.w1"), "b1": zeros((4 * d_model,), f"l{i}.b1"),
                "w2": param((4 * d_model, d_model), name=f"l{i}.w2"), "b2": zeros((d_model,), f"l{i}.b2"),
            }
            self.layers.append(layer)
        self.lnf_g = ones((d_model,), "lnf_g")
        self.lnf_b = zeros((d_model,), "lnf_b")

    def param_count(self):
        return int(sum(p.data.size for p in self.params))

    def forward(self, idx):
        """idx: int array [B, T] -> logits [B, T, V] (tied embedding output)."""
        B, T = idx.shape
        D, H = self.d_model, self.n_head
        dh = D // H
        x = embedding(self.tok_emb, idx) + embedding(self.pos_emb, np.arange(T))
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        for layer in self.layers:
            h = x.layernorm(layer["ln1_g"], layer["ln1_b"])
            q = (h @ layer["wq"] + layer["bq"]).reshape((B, T, H, dh)).transpose((0, 2, 1, 3))
            k = (h @ layer["wk"] + layer["bk"]).reshape((B, T, H, dh)).transpose((0, 2, 1, 3))
            v = (h @ layer["wv"] + layer["bv"]).reshape((B, T, H, dh)).transpose((0, 2, 1, 3))
            scores = (q @ k.transpose((0, 1, 3, 2))) * (1.0 / math.sqrt(dh)) + Tensor(mask)
            attn = scores.softmax() @ v
            attn = attn.transpose((0, 2, 1, 3)).reshape((B, T, D))
            x = x + (attn @ layer["wo"] + layer["bo"])
            h = x.layernorm(layer["ln2_g"], layer["ln2_b"])
            x = x + (((h @ layer["w1"] + layer["b1"]).relu()) @ layer["w2"] + layer["b2"])
        x = x.layernorm(self.lnf_g, self.lnf_b)
        return x @ self.tok_emb.transpose((1, 0))

    def loss(self, idx, targets):
        logits = self.forward(idx)
        B, T, V = logits.shape
        return cross_entropy(logits.reshape((B * T, V)), targets.reshape(-1))

    def generate(self, tokenizer, prompt, max_new=40, temperature=0.8, seed=3):
        rng = np.random.default_rng(seed)
        ids = tokenizer.encode(prompt)
        eos = tokenizer.stoi["<eos>"]
        for _ in range(max_new):
            window = np.array([ids[-self.context:]])
            logits = self.forward(window).data[0, -1]
            probs = np.exp((logits - logits.max()) / max(temperature, 1e-6))
            probs = probs / probs.sum()
            nxt = int(rng.choice(len(probs), p=probs))
            if nxt == eos:
                break
            ids.append(nxt)
        return tokenizer.decode(ids)


class Adam:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            # Decoupled AdamW: only decay 2D non-embedding matrices (skip LayerNorm, biases, embeddings).
            if self.wd > 0 and p.data.ndim >= 2 and p.name not in ("tok_emb", "pos_emb"):
                p.data *= (1.0 - self.lr * self.wd)
            p.data -= self.lr * (mhat / (np.sqrt(vhat) + self.eps))
            p.grad = np.zeros_like(p.data)
