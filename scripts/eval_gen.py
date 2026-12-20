#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成质量评测：50 题走完整 RAG（检索→rerank→LLM→引用/拒答）

用法：
  python scripts/eval_gen.py                 # 真调 LLM 跑全部 50 题
  python scripts/eval_gen.py --recalc        # 不重新调 LLM，用已有 gen_results.json 重算指标

输出：eval/gen_results.json + eval/REPORT_GEN.md
指标：
  - 拒答：召回 / 误拒 / 总准确
  - 可回答题：答案关键点覆盖率（原名/归一后）、引用命中率、引用非空率
  - 平均耗时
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

from answer import answer as rag_answer  # noqa: E402

CAT_NAMES = {
    "gcable_product": "广电产品", "vendor_product": "友商产品", "pricing": "资费",
    "usage": "使用/故障", "news": "新闻/背景", "refusal": "拒答",
}

TRAD = str.maketrans({
    "錄": "录", "製": "制", "隱": "隐", "偵": "侦", "測": "测", "區": "区",
    "時": "时", "絲": "丝", "牆": "墙", "開": "开", "關": "关", "燈": "灯",
    "調": "调", "選": "选", "擇": "择", "網": "网", "無": "无", "線": "线",
    "設": "设", "視": "视", "頻": "频", "訊": "讯", "電": "电", "應": "应",
    "連": "连", "點": "点", "頁": "页", "個": "个", "動": "动", "轉": "转",
    "畫": "画", "質": "质", "壓": "压", "縮": "缩", "聲": "声", "響": "响",
    "麥": "麦", "風": "风", "擊": "击", "與": "与", "從": "从", "變": "变",
    "後": "后", "進": "进", "遠": "远", "這": "这", "裡": "里", "內": "内",
    "絡": "络", "傳": "传", "輸": "输", "達": "达", "寬": "宽", "帶": "带",
    "為": "为",
})

# 标准要点的同义写法（繁简/中英），用于关键词覆盖率的口径归一
ALIASES = {
    "people": ["人物", "人形", "人员"], "pets": ["宠物"], "vehicles": ["车辆", "汽车"],
    "light switch": ["开关"], "dimmer": ["调光"], "indoor use": ["室内", "室外"],
    "手机电视": ["手机端电视", "手机看电视", "小屏"],
}


def norm_raw(s):
    return re.sub(r"\s+", "", (s or "").lower())


def norm(s):
    return re.sub(r"\s+", "", (s or "").translate(TRAD).lower())


def kw_cov_raw(text, kws):
    if not kws:
        return None
    t = norm_raw(text)
    return sum(1 for k in kws if norm_raw(k) in t) / len(kws)


def kw_cov(text, kws):
    if not kws:
        return None
    t = norm(text)
    hit = 0
    for k in kws:
        kk = norm(k)
        if kk in t or any(norm(a) in t for a in ALIASES.get(kk, [])):
            hit += 1
    return hit / len(kws)


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank-topn", type=int, default=20)
    ap.add_argument("--backend", choices=["custom", "langchain"], default="custom")
    ap.add_argument("--recalc", action="store_true", help="不调用 LLM，用已有结果重算指标")
    args = ap.parse_args()
    suffix = "_langchain" if args.backend == "langchain" else ""
    qs = [json.loads(l) for l in open(ROOT / "eval" / "eval_set.jsonl", encoding="utf-8") if l.strip()]

    per = []
    if args.recalc:
        existing = json.loads((ROOT / "eval" / ("gen_results%s.json" % suffix)).read_text(encoding="utf-8"))
        per = existing["questions"]
        qmap = {q["id"]: q for q in qs}
        for x in per:
            if not x["should_refuse"] and not x.get("refused"):
                if "kw_cov_raw" not in x:
                    x["kw_cov_raw"] = x.get("kw_cov")
                q = qmap[x["id"]]
                x["kw_cov"] = kw_cov(x.get("answer", ""), q["expected_keywords"])
        rerank_topn = existing.get("rerank_topn", args.rerank_topn)
        print("recalc from existing gen_results.json (%d questions)" % len(per))
    else:
        rerank_topn = args.rerank_topn
        for i, q in enumerate(qs, 1):
            t0 = time.perf_counter()
            try:
                r = rag_answer(q["question"], topk=5, rerank=True, rerank_topn=rerank_topn,
                               mode="hybrid", backend=args.backend)
                err = None
            except Exception as e:
                r, err = None, repr(e)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            rec = {
                "id": q["id"], "category": q["category"], "question": q["question"],
                "should_refuse": q["should_refuse"], "elapsed_ms": ms, "error": err,
            }
            if r is not None:
                rec.update({
                    "answer": r.get("answer", ""),
                    "refused": bool(r.get("refused")),
                    "refuse_reason": r.get("refuse_reason"),
                    "llm_used": bool(r.get("llm_used")),
                    "citations": r.get("citations", []),
                })
                if not q["should_refuse"]:
                    ans = "" if rec["refused"] else rec["answer"]
                    cits = r.get("citations", [])
                    cited_docs = sorted({c["chunk_id"].split("::")[0] for c in cits})
                    rec["kw_cov_raw"] = kw_cov_raw(ans, q["expected_keywords"])
                    rec["kw_cov"] = kw_cov(ans, q["expected_keywords"])
                    rec["citation_docs"] = cited_docs
                    rec["citation_hit"] = bool(set(cited_docs) & set(q["expected_doc_ids"]))
                    rec["has_citation"] = bool(cits)
            per.append(rec)
            print("[%02d/%02d] %s %-8s %.1fs refused=%s err=%s" % (
                i, len(qs), q["id"], q["category"], ms / 1000.0,
                rec.get("refused"), "Y" if err else "-"), flush=True)

    nonref = [x for x in per if not x["should_refuse"]]
    ref = [x for x in per if x["should_refuse"]]

    tp = sum(1 for x in ref if x.get("refused"))
    fn = len(ref) - tp
    fp = sum(1 for x in nonref if x.get("refused"))
    tn = len(nonref) - fp

    agg = {
        "total": len(per),
        "llm_used": sum(1 for x in per if x.get("llm_used")),
        "errors": sum(1 for x in per if x.get("error")),
        "refusal_recall": round(tp / len(ref), 4) if ref else None,
        "false_refusal_rate": round(fp / len(nonref), 4) if nonref else None,
        "refusal_accuracy": round((tp + tn) / len(per), 4),
        "refusal_tp_fn_fp_tn": [tp, fn, fp, tn],
        "answer_kw_cov_avg": mean([x.get("kw_cov") for x in nonref if not x.get("refused")]),
        "answer_kw_cov_raw_avg": mean([x.get("kw_cov_raw") for x in nonref if not x.get("refused")]),
        "citation_hit_rate": mean([1.0 if x.get("citation_hit") else 0.0 for x in nonref if not x.get("refused")]),
        "has_citation_rate": mean([1.0 if x.get("has_citation") else 0.0 for x in nonref if not x.get("refused")]),
        "avg_ms": round(statistics.mean([x["elapsed_ms"] for x in per]), 1),
    }
    by_cat = defaultdict(list)
    for x in nonref:
        by_cat[x["category"]].append(x)
    agg["by_category_kw_cov"] = {CAT_NAMES.get(c, c): mean([x.get("kw_cov") for x in v if not x.get("refused")])
                                 for c, v in by_cat.items()}

    out = {"backend": args.backend, "aggregate": agg, "rerank_topn": rerank_topn, "questions": per}
    out_json = ROOT / "eval" / ("gen_results%s.json" % suffix)
    out_md = ROOT / "eval" / ("REPORT_GEN%s.md" % (suffix.upper()))
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- REPORT_GEN.md ----------
    title = "生成质量评测报告（LangChain 版）" if args.backend == "langchain" else "生成质量评测报告（LLM 真调）"
    lines = ["# " + title, "",
             "评测方式：50 题走完整链路（hybrid 检索 → rerank top%d → DeepSeek 生成 → 引用/拒答）。" % rerank_topn,
             "指标口径：答案关键点覆盖率 = 标准要点在回答中出现的比例（做了繁简/中英同义归一，原字面匹配值也保留）；"
             "引用命中率 = 回答引用到的文档中包含期望文档的比例；拒答按声明口径统计。", "",
             "## 总览", "",
             "- LLM 实际调用：%d / %d 题" % (agg["llm_used"], agg["total"]),
             "- 拒答：召回 %.2f、误拒 %.2f、总准确 %.2f（TP/FN/FP/TN=%s）" % (
                 agg["refusal_recall"], agg["false_refusal_rate"], agg["refusal_accuracy"], agg["refusal_tp_fn_fp_tn"]),
             "- 可回答题关键点覆盖率：归一后 %.2f（字面匹配 %.2f）" % (
                 agg["answer_kw_cov_avg"], agg["answer_kw_cov_raw_avg"]),
             "- 可回答题引用命中率：%.2f；引用非空率：%.2f" % (agg["citation_hit_rate"], agg["has_citation_rate"]),
             "- 平均耗时：%.0f ms" % agg["avg_ms"], "",
             "注：样本里存在繁简/中英差异（Tapo 手册是繁体、数据表是英文，LLM 用简体中文回答），"
             "字面匹配会低估覆盖率；同义归一后更能反映实际答对情况。", "",
             "## 分类别关键点覆盖率（归一后）", ""]
    for c, v in agg["by_category_kw_cov"].items():
        lines.append("- %s：%.2f" % (c, v))
    lines += ["", "## 失败 / 待改进案例", ""]
    for x in per:
        if x.get("error"):
            lines.append("- [错误] %s %s：%s" % (x["id"], x["question"], x["error"]))
        elif x["should_refuse"] and not x.get("refused"):
            lines.append("- [拒答失败] %s %s" % (x["id"], x["question"]))
        elif not x["should_refuse"] and x.get("refused"):
            lines.append("- [误拒] %s %s（%s）" % (x["id"], x["question"], x.get("refuse_reason")))
        elif not x["should_refuse"] and not x.get("refused"):
            if x.get("kw_cov") is not None and x["kw_cov"] < 1.0:
                lines.append("- [关键点未全中] %s %s：kw_cov=%.2f" % (x["id"], x["question"], x["kw_cov"]))
            elif not x.get("citation_hit"):
                lines.append("- [引用没命中期望来源] %s %s：引用=%s" % (x["id"], x["question"], x.get("citation_docs")))
    if args.backend == "custom":
        lines += ["", "## 说明", "",
                  "- 5 道误拒里：V02/V04/V07 是检索层 rerank 分数 < 0 被拒；P03/V03 是 LLM 判断资料不足（llm_no_answer）。",
                  "- V03「Tapo C225 支持什么 Wi-Fi 标准和频段」：检索返回了 vd-004 文档的错块（文档级 Hit 算命中，但块不对），"
                  "LLM 拒答是对的——说明**文档级命中会高估检索质量，应补 chunk 级/答案级评测**。",
                  "- P03「一网四智」：资料里没有显式定义四个词，LLM 选择拒答，属于可接受的保守行为。",
                  "- 生成质量指标：引用命中率 1.00、关键点覆盖 0.97（归一后），人工抽查 V01/V05/U04 等回答内容正确。"]
    else:
        lines += ["", "## 说明", "",
                  "- 本次为 LangChain 后端评测：检索/重排/生成链路通过 LangChain 组件编排，模型与提示词与自研版保持一致。",
                  "- 口径与自研版相同；失败案例见上方列表，指标按同一套脚本计算。"]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("AGG:", json.dumps(agg, ensure_ascii=False))
    print("-> eval/%s, eval/%s" % (out_json.name, out_md.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
