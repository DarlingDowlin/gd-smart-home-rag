#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""网页 demo（标准库 http.server，无第三方 web 依赖）

用法：python app/server.py --port 8000
然后浏览器打开 http://127.0.0.1:8000
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import answer as rag_answer  # noqa: E402
from search import load_index, get_embedder, get_reranker  # noqa: E402

HTML_PATH = ROOT / "app" / "index.html"


def warmup():
    t0 = time.time()
    try:
        load_index()
        get_embedder()
        get_reranker()
        print("[warmup] models loaded in %.1fs" % (time.time() - t0), flush=True)
        try:
            from langchain_rag import get_faiss, load_documents
            load_documents()
            get_faiss()
            print("[warmup] langchain retriever ready", flush=True)
        except Exception as e:
            print("[warmup] langchain unavailable: %r" % (e,), flush=True)
    except Exception as e:
        print("[warmup] failed: %r" % (e,), flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("[http]", fmt % args, flush=True)

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except BrokenPipeError:
            pass

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, HTML_PATH.read_text(encoding="utf-8"), "text/html; charset=utf-8")
        elif path == "/api/status":
            key, base, model = rag_answer.llm_config()
            chunks, _ = load_index()
            self._send(200, json.dumps({
                "llm_configured": bool(key),
                "model": model if key else None,
                "chunks": len(chunks),
            }, ensure_ascii=False))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if urlparse(self.path).path != "/api/answer":
            self._send(404, json.dumps({"error": "not found"}))
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            q = (payload.get("question") or "").strip()
            if not q:
                self._send(400, json.dumps({"error": "empty question"}, ensure_ascii=False))
                return
            mode = payload.get("mode", "hybrid")
            rerank = bool(payload.get("rerank", True))
            topk = int(payload.get("topk", 5))
            rrn = int(payload.get("rerank_topn", 10))
            backend = (payload.get("backend") or os.environ.get("RAG_BACKEND") or "langchain").lower()
            t0 = time.time()
            r = rag_answer.answer(q, topk=topk, rerank=rerank, rerank_topn=rrn,
                                  mode=mode, backend=backend)
            r["backend"] = r.get("backend", backend)
            r["elapsed_ms"] = round((time.time() - t0) * 1000)
            self._send(200, json.dumps(r, ensure_ascii=False))
        except Exception as e:
            traceback.print_exc()
            self._send(500, json.dumps({"error": repr(e)}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    threading.Thread(target=warmup, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print("RAG demo: http://%s:%d" % (args.host, args.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
