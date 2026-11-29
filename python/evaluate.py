"""Float32 vs int8 quality on TinyStories validation text, samples and memory sizes.

Run from the project folder:  .venv/bin/python -I python/evaluate.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))  # needed in isolated (-I) mode

import numpy as np
from tinylm import Model, Tokenizer, read_config

HF = ROOT / "downloads" / "hf"
MODELS = {"stories260K": "tok512.bin", "stories15M": "tokenizer.bin"}
STORIES = 100
PROMPT = "Once upon a time"


def validation_stories(n):
    text = (HF / "TinyStories-valid.txt").read_text(errors="replace")
    return [s.strip() for s in text.split("<|endoftext|>") if s.strip()][:n]


def score(model, tok, stories):
    """Returns (perplexity per token, bits per character, top-1 token ids)."""
    nll, n_tokens, n_chars, top = 0.0, 0, 0, []
    for story in stories:
        ids = tok.encode(story)[:model.seq + 1]
        logits = model.forward(ids[:-1], model.new_cache()).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        nll -= logp[np.arange(len(ids) - 1), ids[1:]].sum()
        n_tokens += len(ids) - 1
        # characters covered, so models with different vocabularies compare fairly
        n_chars += len(tok.decode(ids[1:]))
        top.append(logits.argmax(axis=1))
    return np.exp(nll / n_tokens), nll / np.log(2) / n_chars, np.concatenate(top)


def memory(path):
    c = read_config(path)
    d, h, layers = c["dim"], c["hidden"], c["layers"]
    kv_dim = c["kv_heads"] * d // c["heads"]
    per_layer = 2 * d * d + 2 * kv_dim * d + 3 * h * d
    head = c["vocab"] * d * (1 if c["shared"] else 2)
    print("config", c)
    print(f"  int8 weights per layer   {per_layer:>11,} bytes")
    print(f"  int8 weights, all layers {per_layer * layers:>11,} bytes")
    print(f"  embedding/output table   {head:>11,} bytes (shared={c['shared']})")
    print(f"  int8 total               {per_layer * layers + head:>11,} bytes")
    for name, size in (("float32", 4), ("float16", 2), ("int8", 1)):
        print(f"  KV cache, {name:8}       {2 * layers * c['seq'] * kv_dim * size:>11,} bytes")


stories = validation_stories(STORIES)
for name, tok_file in MODELS.items():
    path = HF / f"{name}.bin"
    print(f"\n##### {name}")
    memory(path)
    tops = {}
    for kind in ("float32", "int8", "int8_bf16kv"):
        model = Model(path, int8=kind != "float32", kv="bf16" if "bf16" in kind else "f32")
        tok = Tokenizer(HF / tok_file, model.vocab)
        ppl, bpc, tops[kind] = score(model, tok, stories)
        print(f"RESULT,{name},{kind},stories={len(stories)},tokens={tops[kind].size},"
              f"perplexity={ppl:.3f},bits_per_char={bpc:.4f}", flush=True)
        ids = tok.encode(PROMPT)
        print(f"SAMPLE ({kind}): {PROMPT}{tok.decode(model.generate(ids, 120)[len(ids) - 1:], ids[-1])}",
              flush=True)
    for kind in ("int8", "int8_bf16kv"):
        print(f"RESULT,{name},{kind},top1_agreement_with_float32={np.mean(tops['float32'] == tops[kind]):.4f}")
