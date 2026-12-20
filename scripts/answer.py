#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RAG 问答：检索 → 带出处生成 → 资料不足拒答

用法：
  python scripts/answer.py "数字家庭有哪些业务？"
  python scripts/answer.py "..." --topk 5 --no-rerank --json

LLM（OpenAI 兼容接口，环境变量）：
  LLM_API_KEY 或 DEEPSEEK_API_KEY   必填才走 LLM
  LLM_BASE_URL                      默认 https://api.deepseek.com
  LLM_MODEL                         默认 deepseek-chat

没配 key 时退化为「抽取式回答」（直接返回命中原文并带引用），离线也能跑通链路。
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load_dotenv():
    """读项目根目录 .env（KEY=VALUE），不覆盖已有环境变量。"""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


_load_dotenv()

from search import run as retrieve, QUERY_PREFIX  # noqa: E402

REFUSE_THRESHOLD = 0.0  # top1 rerank 分数低于它就拒答（实测正题 > 3，离题 < -1）

SYSTEM_PROMPT = """你是广东广电网络「智慧家庭」业务的问答助手。
规则：
1. 只能依据【资料】回答，不要使用资料以外的知识，不要编造。
2. 每个事实点后用 [编号] 标注来源，例如 [1]。
3. 如果资料不足以回答问题，只输出一行：资料不足，无法回答。
4. 用简体中文回答，简洁但完整。"""


def llm_config():
    key = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    base = (os.environ.get("LLM_BASE_URL") or "https://api.deepseek.com").rstrip("/")
    model = os.environ.get("LLM_MODEL") or "deepseek-chat"
    return key, base, model


def call_llm(messages, timeout=60):
    key, base, model = llm_config()
    if not key:
        return None
    url = base + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "stream": False,
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + key,
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def build_context(hits):
    lines = []
    for i, h in enumerate(hits, 1):
        src = "%s · %s" % (h["vendor"], h["title"])
        if h.get("page"):
            src += "（第 %s 页）" % h["page"]
        lines.append("[%d] 来源：%s\n%s" % (i, src, h["text"]))
    return "\n\n".join(lines)


def extract_citations(answer, hits):
    nums = []
    for m in re.finditer(r"\[(\d+)\]", answer):
        n = int(m.group(1))
        if 1 <= n <= len(hits) and n not in nums:
            nums.append(n)
    citations = []
    for n in nums:
        h = hits[n - 1]
        citations.append({
            "index": n,
            "title": h["title"],
            "vendor": h["vendor"],
            "page": h.get("page"),
            "url": h["url"],
            "chunk_id": h["chunk_id"],
        })
    return citations


def answer(question, topk=5, rerank=True, rerank_topn=20, mode="hybrid", backend=None):
    backend = (backend or os.environ.get("RAG_BACKEND") or "custom").lower()
    if backend == "langchain":
        from langchain_rag import answer_langchain
        return answer_langchain(question, topk=topk, rerank=rerank,
                                rerank_topn=rerank_topn, mode=mode)
    if backend not in ("custom", "legacy"):
        raise ValueError("unknown backend: %s" % backend)

    hits = retrieve(question, mode=mode, topk=topk, rerank=rerank, rerank_topn=rerank_topn)["hits"]

    # 拒答闸一：rerank 最高分太低 → 资料里没有相关内容
    if rerank and hits and hits[0].get("rerank") is not None and hits[0]["rerank"] < REFUSE_THRESHOLD:
        return {
            "question": question,
            "answer": "资料不足，无法回答该问题。",
            "refused": True,
            "refuse_reason": "retrieval_low_score",
            "llm_used": False,
            "citations": [],
            "hits": hits,
        }

    key, base, model = llm_config()
    llm_used = False
    if key:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "【资料】\n%s\n\n【问题】%s" % (build_context(hits), question)},
        ]
        try:
            text = call_llm(messages)
            llm_used = True
        except Exception as e:
            text = None
            llm_error = repr(e)
        else:
            llm_error = None
    else:
        text = None
        llm_error = "no API key (set LLM_API_KEY or DEEPSEEK_API_KEY)"

    # 拒答闸二：模型说资料不足
    if llm_used and text and re.search(r"资料不足|无法回答|资料里没有|没有找到相关", text):
        return {
            "question": question,
            "answer": "资料不足，无法回答该问题。",
            "refused": True,
            "refuse_reason": "llm_no_answer",
            "llm_used": True,
            "citations": [],
            "hits": hits,
            "model": model,
        }

    # 没有 LLM（或调用失败）→ 抽取式回答兜底
    if not llm_used:
        if not hits:
            return {
                "question": question, "answer": "资料不足，无法回答该问题。",
                "refused": True, "refuse_reason": "no_hits", "llm_used": False,
                "citations": [], "hits": [],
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
        }

    if text is None:
        return {
            "question": question, "answer": "回答生成失败，请稍后重试。",
            "refused": False, "refuse_reason": None, "llm_used": False,
            "llm_error": llm_error, "citations": [], "hits": hits,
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
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--rerank-topn", type=int, default=20)
    ap.add_argument("--backend", choices=["custom", "langchain"], default=None,
                    help="检索/生成链路：custom=原手写实现，langchain=LangChain 版")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    r = answer(args.question, args.topk, rerank=not args.no_rerank,
               rerank_topn=args.rerank_topn, mode=args.mode, backend=args.backend)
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
