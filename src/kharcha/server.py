"""Local dashboard: paste text and see what each tokenizer charges for it, the token tax across
Indian languages, and the small GPTs trained with different tokenizers. Standard library HTTP server."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

ORDER = ["bytes", "chars", "mistral_sp", "tekken", "bpe_hi_16k_gpt2split", "bpe_hi_4k", "bpe_hi_16k", "bpe_hi_32k"]
_lock = threading.Lock()


def tokenize_all(toks: dict, text: str, max_pieces: int = 600) -> dict:
    text = text[:4000]
    out = []
    for key in [k for k in ORDER if k in toks] + [k for k in toks if k not in ORDER]:
        t = toks[key]
        if key == "chars":
            continue
        pieces = t.pieces(text)
        out.append({"key": key, "name": t.name, "vocab": t.vocab_size, "count": len(pieces),
                    "pieces": pieces[:max_pieces], "truncated": len(pieces) > max_pieces})
    return {"chars": len(text), "bytes": len(text.encode("utf-8")), "words": len(text.split()), "tokenizers": out}


class Generator:
    """Samples from a trained mini-GPT, if one is shipped in models/."""

    def __init__(self, models_dir: Path, toks: dict):
        self.models = {}
        import torch

        from .gpt import GPT, GPTConfig

        for p in sorted(models_dir.glob("gpt_*.pt")):
            key = p.stem[4:]
            if key not in toks:
                continue
            ck = torch.load(p, map_location="cpu", weights_only=True)
            m = GPT(GPTConfig(**ck["config"]))
            m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
            m.eval()
            self.models[key] = m
        self.toks = toks

    def generate(self, key: str, prompt: str, n: int = 60, seed: int = 0) -> dict:
        import torch

        m, t = self.models[key], self.toks[key]
        ids = t.encode(prompt) or [0]
        g = torch.Generator().manual_seed(seed)
        with _lock:
            out = m.generate(torch.tensor([ids]), n, temperature=0.8, top_k=40, generator=g)[0].tolist()
        new = out[len(ids):]
        text = t.t.decode(new) if hasattr(t, "t") else bytes(new).decode("utf-8", errors="replace")
        return {"prompt": prompt, "continuation": text, "tokens": len(new)}


def make_handler(toks, reports: Path, gen: Generator | None, meta: dict):
    web = resources.files("kharcha") / "web"
    types = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
             ".ttf": "font/ttf", ".txt": "text/plain; charset=utf-8"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                path = "/index.html"
            name = path.lstrip("/")
            if name in ("index.html", "app.js", "style.css") or (name.startswith("fonts/") and "/" not in name[6:]):
                f = web / name
                if f.is_file():
                    return self._send(200, f.read_bytes(), types.get(Path(name).suffix, "application/octet-stream"))
            if path == "/api/meta":
                return self._json(meta | {"generators": sorted(gen.models) if gen else []})
            if path == "/api/tax":
                return self._json(json.loads((reports / "token_tax.json").read_text(encoding="utf-8")))
            if path == "/api/gpt":
                f = reports / "gpt_summary.json"
                return self._json(json.loads(f.read_text()) if f.exists() else {"rows": []})
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > 40000:
                return self._json({"error": "text too long"}, 413)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"error": "bad request"}, 400)
            if self.path == "/api/tokenize":
                return self._json(tokenize_all(toks, str(req.get("text", ""))))
            if self.path == "/api/generate" and gen:
                key = str(req.get("tokenizer", ""))
                if key not in gen.models:
                    return self._json({"error": "no model for that tokenizer"}, 404)
                return self._json(gen.generate(key, str(req.get("prompt", ""))[:300], seed=int(req.get("seed", 0))))
            return self._send(404, b"not found", "text/plain")

    return H


def serve(toks, reports: Path, models_dir: Path, host="127.0.0.1", port=7303):
    gen = None
    try:
        gen = Generator(models_dir, toks)
    except ImportError:
        pass
    meta = {"name": "Kharcha"}
    httpd = ThreadingHTTPServer((host, port), make_handler(toks, reports, gen, meta))
    print(f"Kharcha dashboard on http://{host}:{port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
