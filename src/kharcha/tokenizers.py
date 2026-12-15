"""Tokenizers compared, behind one tiny interface: encode(text) -> list[int], pieces(text) -> list[str].

Only tokenizers whose files come from an official source we can load offline are computed here:
- bytes and characters, the two ends of the scale;
- Mistral's two shipped tokenizers, from the Apache-2.0 `mistral-common` package:
  the 32k SentencePiece of Mistral 7B, and Tekken (131k), used from Mistral NeMo onwards;
- byte-level BPEs we train ourselves on Hindi news (scripts/train_bpe.py).
Numbers for other tokenizers (GPT-2, GPT-4's cl100k_base, Llama, BLOOM, MuRIL, ...) are the
published counts of Petrov et al. (NeurIPS 2023), which we check against our own byte and
character counts on the same text.
"""
from __future__ import annotations

import os
from functools import cache, lru_cache
from pathlib import Path


class Tok:
    name = ""
    vocab_size = 0

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def pieces(self, text: str) -> list[str]:
        """Human-readable pieces, joined back they give the text (a piece may be a part of a character)."""
        raise NotImplementedError


class Bytes(Tok):
    name, vocab_size = "UTF-8 bytes", 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def pieces(self, text):
        out = []
        for ch in text:
            n = len(ch.encode("utf-8"))
            out += [ch] + [""] * (n - 1)
        return out


class Chars(Tok):
    name, vocab_size = "Characters", 0

    def encode(self, text):
        return [ord(c) for c in text]

    def pieces(self, text):
        return list(text)


def _mistral_data() -> Path:
    import mistral_common

    return Path(os.path.dirname(mistral_common.__file__)) / "data"


class MistralSP(Tok):
    name, vocab_size = "Mistral 7B (SentencePiece 32k)", 32000

    def __init__(self):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(_mistral_data() / "tokenizer.model.v1"))

    def encode(self, text):
        return self.sp.encode(text)

    def pieces(self, text):
        chunks = []
        for p in self.sp.encode(text, out_type=str):
            if len(p) == 6 and p.startswith("<0x") and p.endswith(">"):  # byte fallback
                chunks.append(bytes([int(p[3:5], 16)]))
            else:
                chunks.append(p.replace("▁", " ").encode("utf-8"))
        out = _bytes_to_pieces(chunks)
        if out and out[0].startswith(" ") and not text.startswith(" "):
            out[0] = out[0][1:]  # SentencePiece adds a leading space
        return out


class Tekken(Tok):
    name, vocab_size = "Mistral NeMo (Tekken 131k)", 131072

    def __init__(self):
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        self.t = Tekkenizer.from_file(str(_mistral_data() / "tekken_240911.json"))

    def encode(self, text):
        return self.t.encode(text, bos=False, eos=False)

    def pieces(self, text):
        return _bytes_to_pieces([self.t.id_to_byte_piece(i) for i in self.encode(text)])


class OwnBPE(Tok):
    """A byte-level BPE trained by scripts/train_bpe.py (Hugging Face `tokenizers`)."""

    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer

        self.t = Tokenizer.from_file(str(path))
        self.vocab_size = self.t.get_vocab_size()
        k = round(self.vocab_size / 1000)
        self.name = (f"Ours, Hindi BPE, GPT-2 split rule ({k}k)" if "gpt2split" in Path(path).stem
                     else f"Ours, Hindi BPE {k}k")

    def encode(self, text):
        return self.t.encode(text).ids

    def pieces(self, text):
        dec = _byte_decoder()
        return _bytes_to_pieces([bytes(dec[c] for c in self.t.id_to_token(i)) for i in self.encode(text)])


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's byte-to-printable-character table used by byte-level BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _bytes_to_pieces(chunks: list[bytes]) -> list[str]:
    """Decode byte pieces; a piece that ends inside a character carries over to the next."""
    out, carry = [], b""
    for c in chunks:
        buf = carry + c
        try:
            out.append(buf.decode("utf-8"))
            carry = b""
        except UnicodeDecodeError:
            out.append("")
            carry = buf
    if carry:
        out[-1] = carry.decode("utf-8", errors="replace")
    return out


@cache
def registry(bpe_dir: str = "models") -> dict[str, Tok]:
    toks: dict[str, Tok] = {"bytes": Bytes(), "chars": Chars(), "mistral_sp": MistralSP(), "tekken": Tekken()}
    for p in sorted(Path(bpe_dir).glob("bpe_hi_*.json")):
        toks[p.stem] = OwnBPE(p)
    return toks
