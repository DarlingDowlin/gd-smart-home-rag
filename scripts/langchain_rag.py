#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LangChain 版 RAG 链路（与手写 search.py / answer.py 对齐）

使用到的 LangChain 组件：
- Embeddings：OnnxEmbeddings（包住现有 bge-small-zh ONNX 模型，不引入 torch）
- VectorStore / Retriever：FAISS + BM25Retriever（jieba 分词）
- BaseRetriever：RRFRetriever（与旧实现相同的 RRF 融合）
- BaseDocumentCompressor：OnnxRerankCompressor（包住现有 ONNX reranker）
- ContextualCompressionRetriever：先召回、再 rerank
- ChatPromptTemplate + ChatOpenAI + StrOutputParser（LCEL）

用法：
  python scripts/langchain_rag.py "数字家庭有哪些业务？"
  python scripts/langchain_rag.py "..." --mode hybrid --topk 5 --json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from answer import (  # noqa: E402
    REFUSE_THRESHOLD,
    SYSTEM_PROMPT,
    build_context,
    extract_citations,
    llm_config,
)
from search import (  # noqa: E402
    QUERY_PREFIX,
    get_embedder,
    get_reranker,
    load_index,
    tokenize,
)

from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever  # noqa: E402
from langchain_community.retrievers import BM25Retriever  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_core.documents import BaseDocumentCompressor, Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.retrievers import BaseRetriever  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

REFUSE_RE = re.compile(r"资料不足|无法回答|资料里没有|没有找到相关")

_docs_cache = None
_faiss_cache = None
_bm25_cache = {}
_embeddings_cache = None


class OnnxEmbeddings(Embeddings):
    """LangChain Embeddings 适配器：query 加 BGE 前缀，document 不加。"""

    def __init__(self, embedder=None):
        self._embedder = embedder

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        arr = self.embedder.embed(list(texts))
        return arr.tolist()

    def embed_query(self, text: str) -> List[float]:
        arr = self.embedder.embed([QUERY_PREFIX + text])
        return arr[0].tolist()


def load_documents():
    """把 chunks.jsonl 转成 LangChain Document，并保留引用/页码元数据。"""
    global _docs_cache
    if _docs_cache is None:
        chunks, _ = load_index()
        docs = []
        for i, c in enumerate(chunks):
            metadata = {
                "chunk_id": c.get("chunk_id"),
                "doc_id": c.get("doc_id"),
                "title": c.get("title"),
                "category": c.get("category"),
                "source_type": c.get("source_type"),
                "vendor": c.get("vendor"),
                "url": c.get("url"),
                "published_at": c.get("published_at"),
                "page": c.get("page"),
                "chars": c.get("chars"),
                "idx": i,
            }
            docs.append(Document(page_content=c["text"], metadata=metadata))
        _docs_cache = docs
    return _docs_cache


def get_faiss():
    """用已有 embeddings.npy 构建 FAISS，避免重复对 128 个 chunk 做向量化。"""
    global _faiss_cache, _embeddings_cache
    if _faiss_cache is None:
        docs = load_documents()
        _, emb = load_index()
        if _embeddings_cache is None:
            _embeddings_cache = OnnxEmbeddings()
        _faiss_cache = FAISS.from_embeddings(
            [(d.page_content, vector.tolist()) for d, vector in zip(docs, emb)],
            embedding=_embeddings_cache,
            metadatas=[dict(d.metadata) for d in docs],
            ids=[d.metadata["chunk_id"] for d in docs],
        )
    return _faiss_cache


def get_bm25(k: int):
    if k not in _bm25_cache:
        _bm25_cache[k] = BM25Retriever.from_documents(
            load_documents(),
            preprocess_func=tokenize,
            k=k,
            bm25_params={"k1": 1.5, "b": 0.75},
        )
    return _bm25_cache[k]


class RRFRetriever(BaseRetriever):
    """LangChain Retriever：对两路结果做与旧实现一致的 RRF 融合。"""

    retrievers: List[BaseRetriever]
    weights: List[float] = [1.0, 1.0]
    k: int = 5
    rrf_k: int = 60
    limit: int = 200

    def _get_relevant_documents(self, query: str, *, run_manager=None):
        rankings = []
        for r in self.retrievers:
            rankings.append(list(r.invoke(query))[: self.limit])

        scores = {}
        docs = {}
        for weight, ranking in zip(self.weights, rankings):
            for rank, doc in enumerate(ranking, 1):
                key = doc.metadata.get("chunk_id") or doc.page_content
                if key not in scores:
                    scores[key] = 0.0
                    docs[key] = doc
                scores[key] += float(weight) / (self.rrf_k + rank)

        ordered = sorted(scores.items(), key=lambda kv: -kv[1])[: self.k]
        out = []
        for key, score in ordered:
            d = docs[key]
            metadata = dict(d.metadata)
            metadata["rrf_score"] = float(score)
            out.append(Document(page_content=d.page_content, metadata=metadata))
        return out


class OnnxRerankCompressor(BaseDocumentCompressor):
    """LangChain DocumentCompressor：复用现有 bge-reranker ONNX 模型。"""

    reranker: Any = None
    top_n: int = 5

    def compress_documents(self, documents, query, callbacks=None):
        docs = list(documents)
        if not docs:
            return []
        if self.reranker is None:
            return docs[: self.top_n]
        scores = self.reranker.score(query, [d.page_content for d in docs])
        order = sorted(range(len(docs)), key=lambda i: -float(scores[i]))[: self.top_n]
        out = []
        for i in order:
            metadata = dict(docs[i].metadata)
            metadata["rerank_score"] = float(scores[i])
            out.append(Document(page_content=docs[i].page_content, metadata=metadata))
        return out


def build_retriever(mode: str, topk: int, rerank: bool, rerank_topn: int):
    """按旧实现的 mode/topk/rerank 语义构造 LangChain Retriever。"""
    mode = (mode or "hybrid").lower()
    candidate_k = rerank_topn if rerank else topk
    n_docs = len(load_documents())

    if mode == "bm25":
        base = get_bm25(candidate_k)
    elif mode == "vector":
        base = get_faiss().as_retriever(search_kwargs={"k": candidate_k})
    elif mode == "hybrid":
        bm25 = get_bm25(n_docs)
        vector = get_faiss().as_retriever(search_kwargs={"k": n_docs})
        base = RRFRetriever(retrievers=[bm25, vector], weights=[1.0, 1.0], k=candidate_k)
    else:
        raise ValueError("unknown mode: %s" % mode)

    if rerank:
        base = ContextualCompressionRetriever(
            base_compressor=OnnxRerankCompressor(reranker=get_reranker(), top_n=topk),
            base_retriever=base,
        )
    return base


def retrieve(query: str, mode: str = "hybrid", topk: int = 5, rerank: bool = False,
             rerank_topn: int = 20):
    doc_retriever = build_retriever(mode, topk, rerank, rerank_topn)
    docs = doc_retriever.invoke(query)

    hits = []
    for doc in docs:
        md = doc.metadata or {}
        hit = {
            "chunk_id": md.get("chunk_id"),
            "title": md.get("title"),
            "source_type": md.get("source_type"),
            "vendor": md.get("vendor"),
            "page": md.get("page"),
            "url": md.get("url"),
            "text": doc.page_content,
        }
        if md.get("idx") is not None:
            hit["idx"] = int(md["idx"])
        if md.get("rerank_score") is not None:
            hit["rerank"] = float(md["rerank_score"])
            hit["score"] = float(md["rerank_score"])
        elif md.get("rrf_score") is not None:
            hit["score"] = float(md["rrf_score"])
        hits.append(hit)

    return {
        "query": query,
        "mode": mode,
        "rerank": bool(rerank),
        "backend": "langchain",
        "hits": hits,
    }


def build_chain():
    key, base, model = llm_config()
    if not key:
        return None, model
    llm = ChatOpenAI(
        model=model,
        api_key=key,
        base_url=base,
        temperature=0.2,
        timeout=60,
        max_retries=1,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "【资料】\n{context}\n\n【问题】{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain, model


def answer_langchain(question: str, topk: int = 5, rerank: bool = True,
                     rerank_topn: int = 20, mode: str = "hybrid"):
    retrieval = retrieve(question, mode=mode, topk=topk, rerank=rerank,
                         rerank_topn=rerank_topn)
    hits = retrieval["hits"]

    # 拒答闸一：rerank 最高分太低
    if rerank and hits and hits[0].get("rerank") is not None and hits[0]["rerank"] < REFUSE_THRESHOLD:
        return {
            "question": question,
            "answer": "资料不足，无法回答该问题。",
            "refused": True,
            "refuse_reason": "retrieval_low_score",
            "llm_used": False,
            "citations": [],
            "hits": hits,
            "backend": "langchain",
        }

    key, _base, model = llm_config()
    chain, _ = build_chain()
    llm_used = False
    text = None
    llm_error = None
    if key and chain is not None:
        try:
            text = chain.invoke({
                "context": build_context(hits),
                "question": question,
            }).strip()
            llm_used = True
        except Exception as e:  # noqa: BLE001
            llm_error = repr(e)
    else:
        llm_error = "no API key (set LLM_API_KEY or DEEPSEEK_API_KEY)"

    # 拒答闸二：模型判断资料不足
    if llm_used and text and REFUSE_RE.search(text):
        return {
            "question": question,
            "answer": "资料不足，无法回答该问题。",
            "refused": True,
            "refuse_reason": "llm_no_answer",
            "llm_used": True,
            "citations": [],
            "hits": hits,
            "model": model,
            "backend": "langchain",
        }

    # 没有 LLM（或调用失败）→ 与旧实现一致的抽取式兜底
    if not llm_used:
        if not hits:
            return {
                "question": question, "answer": "资料不足，无法回答该问题。",
                "refused": True, "refuse_reason": "no_hits", "llm_used": False,
                "citations": [], "hits": [],
                "backend": "langchain",
            }
        parts = ["（未配置 LLM，以下为检索命中的原文片段）"]
        for i, h in enumerate(hits[:3], 1):
            src = "《%s》%s" % (h["title"], (" 第%s页" % h["page"]) if h.get("page") else "")
            parts.append("[%d] %s：%s" % (i, src, h["text"][:260]))
        ans = "\n".join(parts)
        return {
            "question": question,
            "answer": ans,
            "refused": False,
            "refuse_reason": None,
            "llm_used": False,
            "llm_error": llm_error,
            "citations": extract_citations(ans, hits),
            "hits": hits,
            "backend": "langchain",
        }

    if text is None:
        return {
            "question": question, "answer": "回答生成失败，请稍后重试。",
            "refused": False, "refuse_reason": None, "llm_used": False,
            "llm_error": llm_error, "citations": [], "hits": hits,
            "backend": "langchain",
        }

    return {
        "question": question,
        "answer": text,
        "refused": False,
        "refuse_reason": None,
        "llm_used": True,
        "model": model,
        "citations": extract_citations(text, hits),
        "hits": hits,
        "backend": "langchain",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--rerank-topn", type=int, default=20)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    r = answer_langchain(args.question, topk=args.topk,
                         rerank=not args.no_rerank,
                         rerank_topn=args.rerank_topn, mode=args.mode)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0

    print("Q: %s" % r["question"])
    print("A: %s" % r["answer"])
    if r["citations"]:
        print("引用:")
        for c in r["citations"]:
            page = (" 第%s页" % c["page"]) if c.get("page") else ""
            print("  [%d] 《%s》 %s%s" % (c["index"], c["title"], c["vendor"], page))
            print("       %s" % c["url"])
    if r.get("refused"):
        print("（已拒答：%s）" % r.get("refuse_reason"))
    elif not r["llm_used"]:
        print("（LLM 未使用：%s）" % r.get("llm_error"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
