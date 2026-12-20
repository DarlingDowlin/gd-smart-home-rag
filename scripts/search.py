#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""混合检索：BM25 + 向量 + RRF 融合

用法：
  python scripts/search.py "数字家庭有哪些业务？"
  python scripts/search.py "..." --mode bm25|vector|hybrid --topk 5 --json

依赖：jieba、numpy、onnxruntime、tokenizers（见 scripts/embed_corpus.py）
"""
import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import jieba  # noqa: E402

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："  # BGE 推荐的中文 query 前缀


def tokenize(text):
    words = jieba.lcut(text.lower())
    return [w for w in words if w.strip() and re.search(r"[0-9a-zA-Z\u4e00-\u9fff]", w)]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tokenized = [tokenize(d) for d in docs]
        self.N = len(docs)
        self.avgdl = sum(len(t) for t in self.tokenized) / max(1, self.N)
        df = Counter()
        for t in self.tokenized:
            for w in set(t):
                df[w] += 1
        self.idf = {w: math.log((self.N - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.tokenized]
        self.dl = [len(t) for t in self.tokenized]

    def scores(self, query):
        q = tokenize(query)
        out = np.zeros(self.N)
        for i in range(self.N):
            s = 0.0
            for w in q:
                f = self.tf[i].get(w, 0)
                if f == 0:
                    continue
                idf = self.idf.get(w, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                s += idf * f * (self.k1 + 1) / denom
            out[i] = s
        return out


_index_cache = None
_embedder_cache = None
_reranker_cache = None


def load_index():
    global _index_cache
    if _index_cache is None:
        chunks = [json.loads(l) for l in open(ROOT / "chunks.jsonl", encoding="utf-8") if l.strip()]
        emb = np.load(ROOT / "index" / "embeddings.npy")
        ids = json.loads((ROOT / "index" / "chunk_ids.json").read_text(encoding="utf-8"))
        assert [c["chunk_id"] for c in chunks] == ids
        _index_cache = (chunks, emb)
    return _index_cache


def get_embedder():
    global _embedder_cache
    if _embedder_cache is None:
        from embed_corpus import Embedder
        _embedder_cache = Embedder()
    return _embedder_cache


def get_reranker():
    global _reranker_cache
    if _reranker_cache is None:
        from reranker import Reranker
        _reranker_cache = Reranker()
    return _reranker_cache


def rrf_fuse(rankings, rrf_k=60, limit=60):
    scores = defaultdict(float)
    for order in rankings:
        for rank, idx in enumerate(order[:limit]):
            scores[idx] += 1.0 / (rrf_k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


def run(query, mode="hybrid", topk=5, rerank=False, rerank_topn=20):
    chunks, emb = load_index()
    bm25 = BM25([c["text"] for c in chunks])
    bm_scores = bm25.scores(query)
    vec_scores = None

    if mode in ("vector", "hybrid"):
        qv = get_embedder().embed([QUERY_PREFIX + query])[0]
        vec_scores = emb @ qv

    if mode == "bm25":
        order = np.argsort(-bm_scores).tolist()
        base = {int(i): float(bm_scores[i]) for i in range(len(chunks))}
    elif mode == "vector":
        order = np.argsort(-vec_scores).tolist()
        base = {int(i): float(vec_scores[i]) for i in range(len(chunks))}
    else:
        fused = rrf_fuse([np.argsort(-bm_scores).tolist(), np.argsort(-vec_scores).tolist()], limit=200)
        order = [i for i, _ in fused]
        base = {int(i): float(s) for i, s in fused}

    rerank_scores = {}
    if rerank:
        cand = order[:rerank_topn]
        rr = get_reranker().score(query, [chunks[i]["text"] for i in cand])
        rerank_scores = {int(i): float(s) for i, s in zip(cand, rr)}
        order = sorted(cand, key=lambda i: -rerank_scores[int(i)])

    result = {"query": query, "mode": mode, "rerank": rerank, "hits": []}
    for i in order[:topk]:
        h = {
            "idx": int(i),
            "score": rerank_scores.get(int(i), base.get(int(i), 0.0)),
            "bm25": float(bm_scores[i]),
            "vector": float(vec_scores[i]) if vec_scores is not None else None,
        }
        if rerank:
            h["rerank"] = rerank_scores.get(int(i))
        result["hits"].append(h)

    for h in result["hits"]:
        c = chunks[h["idx"]]
        h.update({
            "chunk_id": c["chunk_id"],
            "title": c["title"],
            "source_type": c["source_type"],
            "vendor": c["vendor"],
            "page": c["page"],
            "url": c["url"],
            "text": c["text"],
        })
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--rerank", action="store_true", help="用 bge-reranker-base 对候选重排")
    ap.add_argument("--rerank-topn", type=int, default=20)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    r = run(args.query, args.mode, args.topk, args.rerank, args.rerank_topn)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0

    print("query: %s   mode=%s%s" % (r["query"], r["mode"], "  +rerank" if r["rerank"] else ""))
    for i, h in enumerate(r["hits"], 1):
        print("\n%d. [%.4f] %s  (%s%s)  %s" % (
            i, h["score"], h["title"], h["vendor"],
            (" p.%s" % h["page"]) if h["page"] else "", h["chunk_id"]))
        snippet = h["text"].replace("\n", " ")[:160]
        print("   " + snippet + ("…" if len(h["text"]) > 160 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
