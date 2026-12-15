"""The token tax: how many tokens the same text costs in each language, relative to English.

FLORES-200 gives the same 2,009 sentences in every language (dev + devtest). Following
Petrov et al. (2023), each language's sentences are joined with spaces and tokenized whole;
the premium of a language is its token count divided by English's.

Writes reports/token_tax.json with our counts, the published counts for the tokenizers we
cannot load here, and a check that our byte and character counts match theirs exactly.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kharcha.tokenizers import registry  # noqa: E402

LANGS = {  # FLORES code -> (name, name in Petrov et al.'s table)
    "eng_Latn": ("English", "English"),
    "hin_Deva": ("Hindi", "Hindi"),
    "urd_Arab": ("Urdu", "Urdu"),
    "ben_Beng": ("Bengali", "Bengali"),
    "mar_Deva": ("Marathi", "Marathi"),
    "guj_Gujr": ("Gujarati", "Gujarati"),
    "pan_Guru": ("Punjabi", "Eastern Panjabi"),
    "ory_Orya": ("Odia", "Odia"),
    "asm_Beng": ("Assamese", "Assamese"),
    "tam_Taml": ("Tamil", "Tamil"),
    "tel_Telu": ("Telugu", "Telugu"),
    "kan_Knda": ("Kannada", "Kannada"),
    "mal_Mlym": ("Malayalam", "Malayalam"),
}
PUBLISHED = {"GPT-2": "GPT-2", "cl100k_base": "GPT-4 / GPT-3.5 (cl100k_base)", "LLAMA": "Llama (SentencePiece 32k)",
             "Qwen": "Qwen", "BLOOM": "BLOOM", "XLM-RoBERTa": "XLM-RoBERTa",
             "MuRIL": "MuRIL (Google, Indian languages)"}


def flores(code: str) -> str:
    d = ROOT / "data" / "flores200_dataset"
    lines = (d / "dev" / f"{code}.dev").read_text(encoding="utf-8").split("\n")
    lines += (d / "devtest" / f"{code}.devtest").read_text(encoding="utf-8").split("\n")
    return " ".join(lines)


def main() -> None:
    toks = registry(str(ROOT / "models"))
    published = {r["Language"]: r for r in csv.DictReader(open(ROOT / "data" / "petrov_lengths.csv", encoding="utf-8"))}
    counts: dict[str, dict[str, int | None]] = {}
    check = {}
    for code, (name, pname) in LANGS.items():
        text = flores(code)
        row = {k: len(t.encode(text)) for k, t in toks.items()}
        pub = published.get(pname, {})
        for col in PUBLISHED:
            v = pub.get(col, "")
            row[f"pub:{col}"] = int(v) if v.isdigit() else None
        counts[name] = row
        check[name] = {"chars_ours": row["chars"], "chars_published": int(pub["UTF-32"]),
                       "bytes_ours": row["bytes"], "bytes_published_byt5": int(pub["ByT5"])}
        print(f"{name:10s}", " ".join(f"{k}={v}" for k, v in row.items() if v is not None))
    eng = counts["English"]
    premium = {lang: {k: (v / eng[k] if v and eng[k] else None) for k, v in row.items()}
               for lang, row in counts.items()}
    names = {k: t.name for k, t in toks.items()} | {f"pub:{k}": v for k, v in PUBLISHED.items()}
    out = {"languages": list(counts), "tokenizers": names, "counts": counts, "premium": premium,
           "check_against_published": check,
           "source": "FLORES-200 dev+devtest; published counts from Petrov et al., NeurIPS 2023"}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "token_tax.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    ok = all(c["chars_ours"] == c["chars_published"] and c["bytes_ours"] == c["bytes_published_byt5"]
             for c in check.values())
    print("matches published byte and character counts:", ok)
    print("\nHindi premium vs English:")
    for k, v in premium["Hindi"].items():
        if v:
            print(f"  {names[k]:45s} {v:.2f}x")


if __name__ == "__main__":
    main()
