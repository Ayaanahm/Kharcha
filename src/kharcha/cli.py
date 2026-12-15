"""kharcha count "text"  |  kharcha serve"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(prog="kharcha")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count", help="token counts for a piece of text under every tokenizer")
    c.add_argument("text")
    c.add_argument("--pieces", action="store_true", help="also print how each tokenizer splits it")
    s = sub.add_parser("serve", help="open the dashboard")
    s.add_argument("--port", type=int, default=7303)
    s.add_argument("--host", default="127.0.0.1")
    for p in (c, s):
        p.add_argument("--models", default=str(ROOT / "models"))
    a = ap.parse_args()
    from .tokenizers import registry

    toks = registry(a.models)
    if a.cmd == "count":
        from .server import tokenize_all

        r = tokenize_all(toks, a.text)
        print(f"{r['chars']} characters, {r['bytes']} bytes, {r['words']} words")
        for t in r["tokenizers"]:
            print(f"  {t['count']:6d}  {t['name']}")
            if a.pieces:
                print("          " + " | ".join(t["pieces"]))
    else:
        from .server import serve

        serve(toks, ROOT / "reports", Path(a.models), a.host, a.port)


if __name__ == "__main__":
    main()
