"""NumPy model for llama2.c "legacy" checkpoints, in float32 and int8.

int8 mode mirrors what the boards will do: weights quantised once per output
row, the input vector quantised on the fly, integer products, float rescale.
Normalisation, softmax, RoPE and the KV cache stay in float32.
"""
import struct
import numpy as np

BOS = 1


def quantise_rows(a):
    """Symmetric int8 per row. Returns (values in [-127, 127], scale per row)."""
    scale = np.abs(a).max(axis=-1, keepdims=True) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    return np.rint(a / scale).astype(np.float32), scale


class Linear:
    def __init__(self, weight, int8):
        self.int8 = int8
        if int8:
            self.w, self.scale = quantise_rows(weight)
        else:
            self.w = weight

    def __call__(self, x):  # x: (T, in) -> (T, out)
        if not self.int8:
            return x @ self.w.T
        # float32 holds these integer sums exactly for rows up to 1040 values
        assert x.shape[1] <= 1040
        xq, xs = quantise_rows(x)
        return (xq @ self.w.T) * xs * self.scale[:, 0]


def rms_norm(x, w):
    return w * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def to_bf16(a):
    """Rounds float32 to bfloat16 precision (half up), exactly as the engine does."""
    bits = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((bits + np.uint32(0x8000)) & np.uint32(0xFFFF0000)).view(np.float32)


def read_config(path):
    with open(path, "rb") as f:
        dim, hidden, layers, heads, kv_heads, vocab, seq = struct.unpack("7i", f.read(28))
    return dict(dim=dim, hidden=hidden, layers=layers, heads=heads, kv_heads=kv_heads,
                vocab=abs(vocab), seq=seq, shared=vocab > 0)


class Model:
    def __init__(self, path, int8=False, kv="f32"):
        assert kv in ("f32", "bf16")
        self.kv_format = kv
        c = read_config(path)
        dim, hidden, layers = c["dim"], c["hidden"], c["layers"]
        heads, kv_heads, vocab, seq = c["heads"], c["kv_heads"], c["vocab"], c["seq"]
        self.dim, self.hidden, self.layers = dim, hidden, layers
        self.heads, self.kv_heads, self.vocab, self.seq = heads, kv_heads, vocab, seq
        self.head_size = dim // heads
        self.shared = c["shared"]
        data = np.fromfile(path, dtype=np.float32, offset=28)
        pos = 0

        def take(*shape):
            nonlocal pos
            n = int(np.prod(shape))
            assert pos + n <= data.size, "checkpoint too short"
            out = data[pos:pos + n].reshape(shape)
            pos += n
            return out

        kv_dim = kv_heads * self.head_size
        emb = take(vocab, dim)
        att_norm = take(layers, dim)
        wq, wk = take(layers, dim, dim), take(layers, kv_dim, dim)
        wv, wo = take(layers, kv_dim, dim), take(layers, dim, dim)
        ffn_norm = take(layers, dim)
        w1, w2 = take(layers, hidden, dim), take(layers, dim, hidden)
        w3 = take(layers, hidden, dim)
        self.final_norm = take(dim)
        take(seq * self.head_size)  # unused precomputed RoPE tables
        out = emb if c["shared"] else take(vocab, dim)
        assert pos == data.size, f"{data.size - pos} values left over"

        self.emb = emb
        if int8:
            q, s = quantise_rows(emb)
            self.emb = q * s
        self.out = Linear(out, int8)
        self.blocks = [
            dict(att_norm=att_norm[i], ffn_norm=ffn_norm[i],
                 **{n: Linear(m[i], int8) for n, m in
                    (("wq", wq), ("wk", wk), ("wv", wv), ("wo", wo),
                     ("w1", w1), ("w2", w2), ("w3", w3))})
            for i in range(layers)]

        freqs = 1.0 / 10000.0 ** (np.arange(0, self.head_size, 2) / self.head_size)
        angle = np.outer(np.arange(seq), freqs)
        self.cos = np.cos(angle).astype(np.float32)
        self.sin = np.sin(angle).astype(np.float32)

    def _rope(self, x, start):  # x: (T, heads, head_size)
        t = x.shape[0]
        c = self.cos[start:start + t, None, :]
        s = self.sin[start:start + t, None, :]
        a, b = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = a * c - b * s
        out[..., 1::2] = a * s + b * c
        return out

    def new_cache(self):
        empty = np.zeros((0, self.kv_heads, self.head_size), np.float32)
        return [(empty, empty) for _ in range(self.layers)]

    def forward(self, tokens, cache):
        """Runs new tokens after those in the cache. Returns logits (T, vocab)."""
        start, t, hs = cache[0][0].shape[0], len(tokens), self.head_size
        assert start + t <= self.seq
        x = self.emb[np.asarray(tokens)]
        # each new position may attend to itself and everything before it
        mask = np.arange(start + t)[None, :] > (start + np.arange(t))[:, None]
        for i, b in enumerate(self.blocks):
            h = rms_norm(x, b["att_norm"])
            q = self._rope(b["wq"](h).reshape(t, self.heads, hs), start)
            k = self._rope(b["wk"](h).reshape(t, self.kv_heads, hs), start)
            v = b["wv"](h).reshape(t, self.kv_heads, hs)
            if self.kv_format == "bf16":
                k, v = to_bf16(k), to_bf16(v)
            k = np.concatenate([cache[i][0], k])
            v = np.concatenate([cache[i][1], v])
            cache[i] = (k, v)
            rep = self.heads // self.kv_heads
            kr, vr = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
            score = q.transpose(1, 0, 2) @ kr.transpose(1, 2, 0) / np.float32(np.sqrt(hs))
            score = np.where(mask[None], -np.inf, score)
            att = softmax(score) @ vr.transpose(1, 0, 2)
            x = x + b["wo"](att.transpose(1, 0, 2).reshape(t, self.dim))
            h = rms_norm(x, b["ffn_norm"])
            a = b["w1"](h)
            silu = a / (1.0 + np.exp(-a))
            x = x + b["w2"](silu * b["w3"](h))
        return self.out(rms_norm(x, self.final_norm))

    def generate(self, prompt_tokens, steps):
        """Greedy decoding, one token at a time, as on the boards."""
        cache, tokens, out = self.new_cache(), list(prompt_tokens), []
        for pos in range(min(steps, self.seq)):
            logits = self.forward([tokens[pos]], cache)[0]
            if pos + 1 >= len(tokens):
                tokens.append(int(np.argmax(logits)))
            if tokens[pos + 1] == BOS:
                break
            out.append(tokens[pos + 1])
        return out


class Tokenizer:
    def __init__(self, path, vocab):
        self.pieces, self.scores = [], []
        with open(path, "rb") as f:
            f.read(4)  # longest token length
            for _ in range(vocab):
                score, n = struct.unpack("fi", f.read(8))
                self.scores.append(score)
                self.pieces.append(f.read(n))
        self.index = {}
        for i, p in enumerate(self.pieces):
            self.index.setdefault(p, i)

    def encode(self, text):
        """BOS followed by greedy best-score merging, as llama2.c does."""
        ids = [self.index[b" "]] if text else []
        for ch in text:
            raw = ch.encode()
            if raw in self.index:
                ids.append(self.index[raw])
            else:
                ids.extend(b + 3 for b in raw)  # byte fallback tokens
        while True:
            best, where, merged = -1e10, None, None
            for i in range(len(ids) - 1):
                j = self.index.get(self.pieces[ids[i]] + self.pieces[ids[i + 1]])
                if j is not None and self.scores[j] > best:
                    best, where, merged = self.scores[j], i, j
            if where is None:
                return [BOS] + ids
            ids[where:where + 2] = [merged]

    def decode(self, ids, previous=BOS):
        out = bytearray()
        for i in ids:
            p = self.pieces[i]
            if previous == BOS and p.startswith(b" "):
                p = p[1:]
            if len(p) == 6 and p.startswith(b"<0x"):
                p = bytes([int(p[3:5], 16)])
            out += p
            previous = i
        return out.decode(errors="replace")
