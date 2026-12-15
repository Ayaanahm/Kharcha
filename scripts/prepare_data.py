"""Hindi news text for training, and FLORES-200 for measuring the token tax.

Inputs (scripts/fetch_data.sh puts them in data/):
- data/bbc_hindi.csv: BBC Hindi articles (Headline, Content, Category), collected by
  Aadi Srivastava (github.com/AadiSrivastava05/BBC-Hindi-News-Dataset-with-web-scraping-script).
- data/flores200_dataset/: FLORES-200 dev and devtest (CC BY-SA 4.0), as packaged by Petrov et al.

Outputs: data/hi_{train,val,test}.txt, split by article with a fixed seed.
"""
from __future__ import annotations

import csv
import random
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(sys.maxsize)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def main() -> None:
    rows = list(csv.DictReader(open(ROOT / "data" / "bbc_hindi.csv", encoding="utf-8")))
    docs = [clean(r["Headline"]) + "\n" + clean(r["Content"]) for r in rows if r["Content"].strip()]
    docs = sorted(set(docs))  # drop exact duplicates, fixed order before shuffling
    random.Random(0).shuffle(docs)
    n = len(docs)
    splits = {"train": docs[: int(n * 0.9)], "val": docs[int(n * 0.9) : int(n * 0.95)], "test": docs[int(n * 0.95) :]}
    for name, ds in splits.items():
        text = "\n\n".join(ds) + "\n"
        (ROOT / "data" / f"hi_{name}.txt").write_text(text, encoding="utf-8")
        print(f"{name}: {len(ds)} articles, {len(text):,} characters, {len(text.encode()):,} bytes")


if __name__ == "__main__":
    main()
