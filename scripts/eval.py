#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""50 题评测 + 检索消融实验

模式：BM25 / 向量 / 混合(RRF) / 混合+Rerank
指标：Hit@1、Hit@3、Hit@5、MRR@10、关键词覆盖@5、平均耗时、拒答准确率

用法：python scripts/eval.py [--backend custom|langchain]
输出：eval/results.json + eval/REPORT.md（LangChain 版输出 *_langchain.json / REPORT_LANGCHAIN.md）
"""
import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from search import run as retrieve  # noqa: E402
from answer import REFUSE_THRESHOLD  # noqa: E402

MODES = [
    ("BM25", "bm25", False),
    ("Vector", "vector", False),
    ("Hybrid(RRF)", "hybrid", False),
    ("Hybrid+Rerank", "hybrid", True),
]

CAT_NAMES = {
    "gcable_product": "广电产品",
    "vendor_product": "友商产品",
    "pricing": "资费",
    "usage": "使用/故障",
    "news": "新闻/背景",
    "refusal": "拒答",
}


def norm(s):
    return re.sub(r"\s+", "", s.lower())


def kw_cov(texts, kws):
    if not kws:
        return None
    joined = norm(" ".join(texts))
    return sum(1 for k in kws if norm(k) in joined) / len(kws)


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["custom", "langchain"], default="custom")
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(ROOT / "eval" / "eval_set.jsonl", encoding="utf-8") if l.strip()]
    print("评测集: %d 题（可回答 %d / 拒答 %d） backend=%s" % (
        len(qs), sum(1 for q in qs if not q["should_refuse"]), sum(1 for q in qs if q["should_refuse"]), args.backend))

    retrieve_fn = retrieve
    if args.backend == "langchain":
        from langchain_rag import retrieve as lc_retrieve
        retrieve_fn = lc_retrieve

    # 预热：先加载一次模型，避免第一次查询把加载时间算进延迟
    retrieve_fn("预热查询", mode="hybrid", topk=5, rerank=True)

    results = {"backend": args.backend, "benchmark": "eval/eval_set.jsonl", "total": len(qs),
               "modes": {}, "details": {}}
    for label, mode, rerank in MODES:
        per = []
        for q in qs:
            t0 = time.perf_counter()
            r = retrieve_fn(q["question"], mode=mode, topk=10, rerank=rerank, rerank_topn=20)
            ms = (time.perf_counter() - t0) * 1000
            hits = r["hits"]
            doc_ids = [h["chunk_id"].split("::")[0] for h in hits]
            top_rr = hits[0].get("rerank") if (rerank and hits) else None
            rec = {
                "id": q["id"], "category": q["category"], "question": q["question"],
                "docs_top5": doc_ids[:5], "ms": round(ms, 1), "top_rerank": top_rr,
            }
            if q["should_refuse"]:
                rec["refused"] = (top_rr is None or top_rr < REFUSE_THRESHOLD) if rerank else None
            else:
                exp = set(q["expected_doc_ids"])
                rank = next((i + 1 for i, d in enumerate(doc_ids) if d in exp), None)
                rec["rank"] = rank
                rec["hit1"] = rank == 1
                rec["hit3"] = rank is not None and rank <= 3
                rec["hit5"] = rank is not None and rank <= 5
                rec["mrr"] = 1.0 / rank if rank else 0.0
                rec["kw_cov"] = kw_cov([h["text"] for h in hits[:5]], q["expected_keywords"])
                rec["would_refuse"] = (top_rr is not None and top_rr < REFUSE_THRESHOLD) if rerank else None
            per.append(rec)

        nonref = [x for x in per if "hit1" in x]
        agg = {
            "hit@1": mean([x["hit1"] for x in nonref]),
            "hit@3": mean([x["hit3"] for x in nonref]),
            "hit@5": mean([x["hit5"] for x in nonref]),
            "mrr@10": mean([x["mrr"] for x in nonref]),
            "kw_cov@5": mean([x["kw_cov"] for x in nonref]),
            "avg_ms": round(statistics.mean([x["ms"] for x in per]), 1),
        }
        if rerank:
            ref = [x for x in per if x["category"] == "refusal"]
            tp = sum(1 for x in ref if x["refused"])
            fn = len(ref) - tp
            fp = sum(1 for x in nonref if x.get("would_refuse"))
            tn = len(nonref) - fp
            agg["refusal_recall"] = round(tp / len(ref), 4) if ref else None
            agg["false_refusal_rate"] = round(fp / len(nonref), 4) if nonref else None
            agg["refusal_accuracy"] = round((tp + tn) / len(per), 4)
            agg["refusal_tp_fn_fp_tn"] = [tp, fn, fp, tn]

        # 分类别（只对可回答题）
        by_cat = defaultdict(list)
        for x in nonref:
            by_cat[x["category"]].append(x)
        agg["by_category_hit@3"] = {
            CAT_NAMES.get(c, c): mean([x["hit3"] for x in v]) for c, v in by_cat.items()
        }

        results["modes"][label] = agg
        results["details"][label] = per
        print("%-15s Hit@1=%.2f Hit@3=%.2f Hit@5=%.2f MRR=%.4f kw=%.2f  %.0fms" % (
            label, agg["hit@1"], agg["hit@3"], agg["hit@5"], agg["mrr@10"], agg["kw_cov@5"], agg["avg_ms"]))
        if rerank:
            print("  拒答: 召回=%.2f  误拒=%.2f  总准确=%.2f  TP/FN/FP/TN=%s" % (
                agg["refusal_recall"], agg["false_refusal_rate"], agg["refusal_accuracy"], agg["refusal_tp_fn_fp_tn"]))

    suffix = "_langchain" if args.backend == "langchain" else ""
    out_json = ROOT / "eval" / ("results%s.json" % suffix)
    out_md = ROOT / "eval" / ("REPORT%s.md" % suffix.upper())
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- REPORT.md ----------
    title = "评测报告（LangChain 版）" if args.backend == "langchain" else "评测报告（12/15）"
    lines = ["# " + title, "",
             "评测集：`eval/eval_set.jsonl`，共 %d 题（可回答 40 / 拒答 10）。" % len(qs),
             "评测口径：检索结果按 chunk 的 doc_id 命中即算找到；MRR 取第一条命中排名的倒数；"
             "关键词覆盖@5 是标准要点在 top5 文本里出现的比例（生成质量评测见 REPORT_GEN / REPORT_GEN_LANGCHAIN）。", "",
             "| 方法 | Hit@1 | Hit@3 | Hit@5 | MRR@10 | 关键词覆盖@5 | 平均耗时 |",
             "|---|---|---|---|---|---|---|"]
    for label, _, _ in MODES:
        a = results["modes"][label]
        lines.append("| %s | %.2f | %.2f | %.2f | %.4f | %.2f | %.0f ms |" % (
            label, a["hit@1"], a["hit@3"], a["hit@5"], a["mrr@10"], a["kw_cov@5"], a["avg_ms"]))
    lines += ["", "## 拒答（Hybrid+Rerank）", ""]
    a = results["modes"]["Hybrid+Rerank"]
    lines += ["- 拒答召回：%.2f（10 道无资料题被正确拒答的比例）" % a["refusal_recall"],
              "- 误拒率：%.2f（40 道可回答题被误拒的比例）" % a["false_refusal_rate"],
              "- 总准确率：%.2f" % a["refusal_accuracy"],
              "- TP/FN/FP/TN：%s" % a["refusal_tp_fn_fp_tn"],
              "- 阈值：rerank top1 < %.1f" % REFUSE_THRESHOLD, ""]
    lines += ["## 分类别 Hit@3（Hybrid+Rerank）", ""]
    for c, v in a["by_category_hit@3"].items():
        lines.append("- %s：%.2f" % (c, v))
    lines += ["", "## 失败案例分析（Hybrid+Rerank）", ""]
    hd = results["details"]["Hybrid+Rerank"]
    for x in hd:
        if x["category"] == "refusal":
            if not x["refused"]:
                lines.append("- [拒答失败] %s %s：top1=%s top_rerank=%.2f" % (
                    x["id"], x["question"], x["docs_top5"][:1], x["top_rerank"] or -999))
        else:
            if not x["hit3"]:
                lines.append("- [未命中] %s %s：rank=%s top5=%s" % (
                    x["id"], x["question"], x["rank"], x["docs_top5"]))
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("-> eval/%s, eval/%s" % (out_json.name, out_md.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
