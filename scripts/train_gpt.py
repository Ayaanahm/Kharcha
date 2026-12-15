"""Train the same small GPT on Hindi news with one tokenizer, and measure it in bits per byte.

    python scripts/train_gpt.py bpe_hi_16k --steps 2000

Bits per byte lets different tokenizers be compared fairly: it is the total surprise of the
model on the held-out text, in bits, divided by the text's length in UTF-8 bytes, so a
tokenizer that makes more tokens gets no free advantage.
Every model sees the same number of tokens per step and the same number of steps.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kharcha.gpt import GPT, GPTConfig  # noqa: E402
from kharcha.tokenizers import registry  # noqa: E402

EVAL_CHARS = {"val": 100_000, "test": 300_000}  # the same articles for every tokenizer


def split_text(split: str) -> str:
    """Training text whole; for val and test, the first articles up to a fixed size."""
    text = (ROOT / "data" / f"hi_{split}.txt").read_text(encoding="utf-8")
    if split not in EVAL_CHARS:
        return text
    docs, n = [], 0
    for doc in text.split("\n\n"):
        if n >= EVAL_CHARS[split]:
            break
        docs.append(doc)
        n += len(doc) + 2
    return "\n\n".join(docs) + "\n\n"


def encode_split(tok, name: str, split: str, cache: Path) -> np.ndarray:
    f = cache / f"{name}_{split}.npy"
    if f.exists():
        return np.load(f)
    text = split_text(split)
    ids = []
    for doc in text.split("\n\n"):  # encode article by article, so the tokenizer never sees a huge string
        if doc.strip():
            ids.extend(tok.encode(doc + "\n\n"))
    arr = np.asarray(ids, dtype=np.int32)
    np.save(f, arr)
    return arr


@torch.no_grad()
def bits_per_byte(model, ids: np.ndarray, n_bytes: int, block: int) -> float:
    """Non-overlapping windows over the whole held-out text."""
    model.eval()
    total = 0.0
    starts = range(0, len(ids) - 1, block)
    for s in starts:
        chunk = torch.from_numpy(ids[s : s + block + 1].astype(np.int64))
        if len(chunk) < 2:
            continue
        _, loss = model(chunk[None, :-1], chunk[None, 1:], reduction="sum")
        total += loss.item()
    return total / math.log(2) / n_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--work", default=str(ROOT / "work"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    tok = registry(str(ROOT / "models"))[a.tokenizer]
    train = encode_split(tok, a.tokenizer, "train", work)
    val = encode_split(tok, a.tokenizer, "val", work)
    test = encode_split(tok, a.tokenizer, "test", work)
    vocab = int(max(train.max(), val.max(), test.max())) + 1
    vocab = max(vocab, tok.vocab_size or 0)
    bytes_of = {s: len(split_text(s).encode("utf-8")) for s in ("train", "val", "test")}
    bpt = bytes_of["train"] / len(train)
    print(f"{a.tokenizer}: vocab {vocab}, train {len(train):,} tokens, {bpt:.2f} bytes/token")

    model = GPT(GPTConfig(vocab_size=vocab, block_size=a.block))
    print(f"parameters: {model.n_params(False):,} total, {model.n_params():,} without embeddings")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))) * 0.9 + 0.1)
    rng = np.random.default_rng(a.seed)
    curve, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        model.train()
        ix = rng.integers(0, len(train) - a.block - 1, a.batch)
        x = torch.from_numpy(np.stack([train[i : i + a.block] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([train[i + 1 : i + 1 + a.block] for i in ix]).astype(np.int64))
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == a.steps:
            vb = bits_per_byte(model, val, bytes_of["val"], a.block)
            curve.append({"step": step, "train_loss": round(loss.item(), 4), "val_bpb": round(vb, 4),
                          "seconds": round(time.time() - t0)})
            print(f"step {step}: loss {loss.item():.3f}, val {vb:.3f} bits/byte ({time.time() - t0:.0f}s)")
    test_bpb = bits_per_byte(model, test, bytes_of["test"], a.block)
    out = {"tokenizer": a.tokenizer, "name": tok.name, "vocab_size": vocab, "seed": a.seed,
           "steps": a.steps, "batch": a.batch, "block": a.block,
           "params_total": model.n_params(False), "params_non_embedding": model.n_params(),
           "bytes_per_token": bytes_of["train"] / len(train),
           "chars_per_context": a.block * len(split_text("test")) / len(test),
           "test_bits_per_byte": test_bpb, "curve": curve, "seconds": round(time.time() - t0)}
    (ROOT / "reports" / "gpt").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "gpt" / f"{a.tokenizer}_{a.seed}.json").write_text(json.dumps(out, indent=1))
    torch.save({"config": model.config.__dict__, "state": model.state_dict()}, work / f"gpt_{a.tokenizer}_{a.seed}.pt")
    print(f"test: {test_bpb:.4f} bits/byte; {out['chars_per_context']:.0f} characters fit in {a.block} tokens")


if __name__ == "__main__":
    main()
