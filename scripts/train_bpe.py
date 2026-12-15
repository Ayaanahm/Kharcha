"""Train byte-level BPE tokenizers on the Hindi training split only.

    python scripts/train_bpe.py 4000 16000 32000            # script-aware split (default)
    python scripts/train_bpe.py 16000 --split gpt2          # GPT-2's split rule, for comparison

Before BPE runs, text is cut into words by a regular expression. GPT-2's rule takes runs of
letters (\\p{L}), but Hindi vowel signs and the virama are combining marks (\\p{M}), so the
rule cuts most Hindi words apart at every vowel sign and BPE can never merge them back.
The script-aware rule keeps marks inside words.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
GPT2 = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
MARKS = r"""'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"""


def train(vocab_size: int, split: str) -> Path:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(GPT2 if split == "gpt2" else MARKS), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=["<|doc|>"])
    tok.train([str(ROOT / "data" / "hi_train.txt")], trainer)
    suffix = "_gpt2split" if split == "gpt2" else ""
    out = ROOT / "models" / f"bpe_hi_{vocab_size // 1000}k{suffix}.json"
    out.parent.mkdir(exist_ok=True)
    tok.save(str(out))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="*", type=int, default=[4000, 16000, 32000])
    ap.add_argument("--split", choices=["marks", "gpt2"], default="marks")
    a = ap.parse_args()
    for v in a.sizes:
        print("saved", train(v, a.split))
