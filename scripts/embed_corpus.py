#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 bge-small-zh-v1.5 (ONNX) 给 chunks.jsonl 生成向量

依赖：onnxruntime、tokenizers、numpy
模型：首次运行从 hf-mirror.com 下载到 models/bge-small-zh-v1.5/
输出：index/embeddings.npy（L2 归一化 float32）+ index/chunk_ids.json
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"
MIRROR = (os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com").rstrip("/")
REPO = "Qdrant/bge-small-zh-v1.5"
FILES = ["model_optimized.onnx", "tokenizer.json", "config.json"]
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36"
BATCH = 16
MAX_LEN = 512


def ensure_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        p = MODEL_DIR / name
        if p.exists() and p.stat().st_size > 100:
            continue
        url = "%s/%s/resolve/main/%s" % (MIRROR, REPO, name)
        print("downloading", url)
        part = p.with_name(p.name + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=180) as r, open(part, "wb") as out:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        part.replace(p)
        print("  saved %.1f MB" % (p.stat().st_size / 1024 / 1024))


def load_tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tok.enable_truncation(max_length=MAX_LEN)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    return tok


class Embedder:
    def __init__(self):
        import onnxruntime as ort
        self.tok = load_tokenizer()
        self.sess = ort.InferenceSession(str(MODEL_DIR / "model_optimized.onnx"),
                                         providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]

    def embed(self, texts, batch=BATCH):
        all_emb = []
        for i in range(0, len(texts), batch):
            batch_texts = texts[i:i + batch]
            encs = self.tok.encode_batch(batch_texts)
            feeds = {}
            if "input_ids" in self.input_names:
                feeds["input_ids"] = np.array([e.ids for e in encs], dtype=np.int64)
            if "attention_mask" in self.input_names:
                feeds["attention_mask"] = np.array([e.attention_mask for e in encs], dtype=np.int64)
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            out = self.sess.run(None, feeds)
            last = out[0]  # [batch, seq, 512]
            cls = last[:, 0, :].astype(np.float32)  # BGE 用 CLS pooling
            cls = cls / np.clip(np.linalg.norm(cls, axis=1, keepdims=True), 1e-9, None)
            all_emb.append(cls)
        return np.vstack(all_emb).astype(np.float32)


def main():
    ensure_model()
    rows = [json.loads(l) for l in open(ROOT / "chunks.jsonl", encoding="utf-8") if l.strip()]
    texts = [r["text"] for r in rows]
    print("chunks:", len(texts))

    t0 = time.time()
    emb = Embedder().embed(texts)
    print("embedded %s in %.1fs (dim=%d)" % (emb.shape, time.time() - t0, emb.shape[1]))

    out_dir = ROOT / "index"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "chunk_ids.json").write_text(
        json.dumps([r["chunk_id"] for r in rows], ensure_ascii=False), encoding="utf-8")
    print("-> index/embeddings.npy, index/chunk_ids.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
