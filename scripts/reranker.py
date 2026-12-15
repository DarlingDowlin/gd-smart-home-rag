#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bge-reranker-base (ONNX int8) cross-encoder 重排器

首次使用会从 hf-mirror.com 下载到 models/bge-reranker-base/（约 280MB）
"""
import os
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "bge-reranker-base"
MIRROR = (os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com").rstrip("/")
REPO = "Xenova/bge-reranker-base"
FILES = {
    "model_quantized.onnx": "onnx/model_quantized.onnx",
    "tokenizer.json": "tokenizer.json",
    "config.json": "config.json",
}
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36"
MAX_LEN = 512


def _download_with_resume(url, part, retries=8):
    import time
    for attempt in range(retries):
        pos = part.stat().st_size if part.exists() else 0
        try:
            headers = {"User-Agent": UA}
            if pos > 0:
                headers["Range"] = "bytes=%d-" % pos
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                status = getattr(r, "status", 200)
                mode = "ab" if (pos > 0 and status == 206) else "wb"
                if mode == "wb":
                    pos = 0
                with open(part, mode) as out:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                        pos += len(chunk)
            return True
        except Exception as e:
            print("  retry %d/%d: %r" % (attempt + 1, retries, e))
            time.sleep(2)
    return False


def ensure_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        p = MODEL_DIR / local
        if p.exists() and p.stat().st_size > 100:
            continue
        url = "%s/%s/resolve/main/%s" % (MIRROR, REPO, remote)
        print("downloading", url)
        part = p.with_name(p.name + ".part")
        if not _download_with_resume(url, part):
            raise RuntimeError("download failed: " + url)
        part.replace(p)
        print("  saved %.1f MB" % (p.stat().st_size / 1024 / 1024))


class Reranker:
    def __init__(self):
        ensure_model()
        from tokenizers import Tokenizer
        import onnxruntime as ort
        self.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tok.enable_truncation(max_length=MAX_LEN)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.sess = ort.InferenceSession(str(MODEL_DIR / "model_quantized.onnx"),
                                         providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]

    def score(self, query, passages, batch=8):
        scores = []
        for i in range(0, len(passages), batch):
            part = passages[i:i + batch]
            encs = self.tok.encode_batch([(query, p) for p in part])
            feeds = {}
            if "input_ids" in self.input_names:
                feeds["input_ids"] = np.array([e.ids for e in encs], dtype=np.int64)
            if "attention_mask" in self.input_names:
                feeds["attention_mask"] = np.array([e.attention_mask for e in encs], dtype=np.int64)
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            out = self.sess.run(None, feeds)[0]
            scores.extend(np.asarray(out).reshape(-1).tolist())
        return scores
