#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 corpus/gd 的官网正文 + PDF 页级文本切成检索用 chunk

切分策略：
- 按中文句子边界（。！？!?；; 换行）切句，再按 target 字符数打包
- 单句超过 max_len 时按字符硬切
- 相邻 chunk 保留 overlap 句，避免跨块丢上下文
- 每个 chunk 带完整元数据（doc_id / 来源 / vendor / url / 日期 / PDF 页码）

用法：python scripts/chunk_corpus.py
输出：chunks.jsonl + chunks_stats.json
"""
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TARGET = 450      # 目标 chunk 字符数
MAX_LEN = 700     # 单 chunk 上限
OVERLAP_SENTS = 1 # 相邻 chunk 重叠句数
MIN_TAIL = 40     # 末尾小于该长度并入上一块/丢弃

SENT_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;\n]?")


def split_sentences(text):
    return [m.group(0).strip() for m in SENT_RE.finditer(text) if m.group(0).strip()]


def chunk_text(text, target=TARGET, max_len=MAX_LEN, overlap=OVERLAP_SENTS):
    sents = split_sentences(text)
    chunks, cur = [], []
    cur_len = 0

    def flush(keep_overlap):
        nonlocal cur, cur_len
        body = " ".join(cur).strip()
        if body:
            chunks.append(body)
        if keep_overlap and overlap:
            cur = cur[-overlap:]
            cur_len = sum(len(x) for x in cur)
        else:
            cur, cur_len = [], 0

    for s in sents:
        if len(s) > max_len:
            # 超长句：先把已有内容落块，再硬切
            if cur:
                flush(False)
            for k in range(0, len(s), target):
                part = s[k:k + target].strip()
                if part:
                    chunks.append(part)
            continue

        if cur and cur_len + len(s) > max_len:
            flush(True)

        cur.append(s)
        cur_len += len(s)
        if cur_len >= target:
            flush(True)

    # 收尾：如果只剩重叠部分（与上一块重复）就丢掉
    if cur:
        tail = " ".join(cur).strip()
        prev = chunks[-1] if chunks else ""
        if tail and tail not in prev and len(tail) >= MIN_TAIL:
            chunks.append(tail)

    # 去掉空块/去重
    out, seen = [], set()
    for c in chunks:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    chunks = []
    skipped = []

    # ---------- 1) 广东广电官网 ----------
    gd_rows = load_jsonl(ROOT / "manifest.jsonl")
    for row in gd_rows:
        if row.get("extract_mode") in ("image_only", "empty") or row["chars"] < 60:
            skipped.append({"id": row["id"], "title": row["title"], "reason": row.get("extract_mode")})
            continue
        p = ROOT / row["text_path"]
        if not p.exists():
            skipped.append({"id": row["id"], "title": row["title"], "reason": "missing_text"})
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        if lines and lines[0].strip() == row["title"].strip():
            lines = lines[1:]
        body = "\n".join(lines).strip()
        for i, c in enumerate(chunk_text(body)):
            chunks.append({
                "chunk_id": "%s::c%03d" % (row["id"], i),
                "doc_id": row["id"],
                "title": row["title"],
                "category": row["category"],
                "source_type": row["source_type"],
                "vendor": row["vendor"],
                "url": row["url"],
                "published_at": row.get("published_at", ""),
                "page": None,
                "chars": len(c),
                "text": c,
            })

    # ---------- 2) 友商 PDF（逐页切，保留页码） ----------
    v_rows = load_jsonl(ROOT / "manifest_vendor_text.jsonl")
    for row in v_rows:
        if row.get("chars", 0) < 60:
            skipped.append({"id": row["id"], "title": row["title"], "reason": "image_only_pdf"})
            continue
        p = ROOT / row["pages_jsonl"]
        if not p.exists():
            skipped.append({"id": row["id"], "title": row["title"], "reason": "missing_pages"})
            continue
        for page in load_jsonl(p):
            text = page.get("text", "").strip()
            if len(text) < 30:
                continue
            for i, c in enumerate(chunk_text(text)):
                chunks.append({
                    "chunk_id": "%s::p%02d::c%03d" % (row["id"], page["page"], i),
                    "doc_id": row["id"],
                    "title": row["title"],
                    "category": row.get("category", "vendor_manual"),
                    "source_type": row["source_type"],
                    "vendor": row["vendor"],
                    "url": row["url"],
                    "published_at": row.get("published_at", ""),
                    "page": page["page"],
                    "chars": len(c),
                    "text": c,
                })

    # ---------- 3) 落盘 + 统计 ----------
    out = ROOT / "chunks.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = [c["chars"] for c in chunks] or [0]
    by_source = {}
    for c in chunks:
        by_source[c["source_type"]] = by_source.get(c["source_type"], 0) + 1
    stats = {
        "total_chunks": len(chunks),
        "by_source_type": by_source,
        "chars_total": sum(sizes),
        "chars_avg": round(statistics.mean(sizes), 1),
        "chars_median": statistics.median(sizes),
        "chars_min": min(sizes),
        "chars_max": max(sizes),
        "params": {"target": TARGET, "max_len": MAX_LEN, "overlap_sents": OVERLAP_SENTS},
        "skipped_docs": skipped,
    }
    (ROOT / "chunks_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("chunks: %d  (官网 %d / PDF %d)" % (
        len(chunks),
        by_source.get("gcable_official", 0),
        sum(v for k, v in by_source.items() if k != "gcable_official"),
    ))
    print("大小: avg=%.0f  median=%.0f  min=%d  max=%d" % (
        stats["chars_avg"], stats["chars_median"], stats["chars_min"], stats["chars_max"]))
    print("跳过 %d 篇（图片页/无文本）: %s" % (
        len(skipped), ", ".join(s["id"] for s in skipped[:12]) + ("..." if len(skipped) > 12 else "")))
    print("-> chunks.jsonl / chunks_stats.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
