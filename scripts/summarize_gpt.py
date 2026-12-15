"""Collect the mini-GPT runs into reports/gpt_summary.json (for the dashboard) and reports/gpt.md."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kharcha.tokenizers import registry

ORDER = ["bytes", "bpe_hi_4k", "bpe_hi_16k", "bpe_hi_16k_gpt2split"]


def main() -> None:
    runs = defaultdict(list)
    for p in sorted((ROOT / "reports" / "gpt").glob("*.json")):
        r = json.loads(p.read_text())
        runs[r["tokenizer"]].append(r)
    toks = registry(str(ROOT / "models"))
    rows = []
    for key in sorted(runs, key=lambda k: ORDER.index(k) if k in ORDER else 99):
        rs = runs[key]
        bpb = np.array([r["test_bits_per_byte"] for r in rs])
        rows.append({"key": key, "name": toks[key].name if key in toks else key, "seeds": [r["seed"] for r in rs],
                     "bpb": float(bpb.mean()), "bpb_sd": float(bpb.std(ddof=1)) if len(bpb) > 1 else None,
                     "ctx_chars": float(np.mean([r["chars_per_context"] for r in rs])),
                     "bytes_per_token": float(np.mean([r["bytes_per_token"] for r in rs])),
                     "vocab": rs[0].get("vocab_size"), "params": rs[0].get("params_non_embedding"),
                     "steps": rs[0].get("steps")})
    r0 = next(iter(runs.values()))[0] if runs else {}
    note = (f"Same model size, data and {r0.get('steps', '?')} training steps for each tokenizer. "
            "Bits per byte is measured on the same held-out articles, so lower means better prediction "
            "whatever the tokenizer.") if rows else ""
    (ROOT / "reports" / "gpt_summary.json").write_text(json.dumps({"rows": rows, "note": note}, indent=1))
    lines = ["| Tokenizer | Test bits per byte (lower is better) | Characters in a 256-token context |",
             "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['bpb']:.3f} | {r['ctx_chars']:.0f} |")
    (ROOT / "reports" / "gpt.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
