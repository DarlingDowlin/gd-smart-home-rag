#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 raw/vendor 下的 PDF 抽成文本 + 页级 JSONL

依赖：pip install pymupdf
用法：python scripts/parse_pdfs.py
输出：
  corpus/vendor/<id>_<name>.txt        逐页文本（带 [PAGE n] 标记）
  corpus/vendor/<id>_<name>.pages.jsonl 每页一条记录（page, chars, text）
  manifest_vendor_text.jsonl           解析结果清单（页数/字符数）
"""
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
TZ = timezone(timedelta(hours=8))


def clean_page(t):
    lines = []
    for line in t.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def main():
    rows = [json.loads(l) for l in open(ROOT / "manifest_vendor.jsonl", encoding="utf-8") if l.strip()]
    out_dir = ROOT / "corpus" / "vendor"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for row in rows:
        pdf_path = ROOT / row["raw_path"]
        if not pdf_path.exists():
            print("[SKIP] 缺文件:", pdf_path)
            continue
        doc = pymupdf.open(str(pdf_path))
        pages = []
        for i, page in enumerate(doc, 1):
            pages.append(clean_page(page.get_text("text") or ""))
        doc.close()

        stem = pdf_path.stem
        txt_path = out_dir / (row["id"] + "_" + stem + ".txt")
        pj_path = out_dir / (row["id"] + "_" + stem + ".pages.jsonl")

        parts = ["# %s %s" % (row["id"], row["title"]), "# vendor: %s" % row["vendor"], ""]
        for i, t in enumerate(pages, 1):
            parts.append("[PAGE %d]" % i)
            parts.append(t)
            parts.append("")
        txt_path.write_text("\n".join(parts), encoding="utf-8")

        with open(pj_path, "w", encoding="utf-8") as f:
            for i, t in enumerate(pages, 1):
                f.write(json.dumps({"doc_id": row["id"], "page": i, "chars": len(t), "text": t},
                                   ensure_ascii=False) + "\n")

        total = sum(len(t) for t in pages)
        nonempty = sum(1 for t in pages if t)
        rec = {
            "id": row["id"],
            "title": row["title"],
            "vendor": row["vendor"],
            "source_type": "vendor_manual",
            "url": row["url"],
            "pages": len(pages),
            "nonempty_pages": nonempty,
            "chars": total,
            "text_path": str(txt_path.relative_to(ROOT)).replace("\\", "/"),
            "pages_jsonl": str(pj_path.relative_to(ROOT)).replace("\\", "/"),
            "parsed_at": datetime.now(TZ).isoformat(timespec="seconds"),
        }
        manifest.append(rec)
        print("[OK] %s  %-28s pages=%-3d nonempty=%-3d chars=%d" % (
            row["id"], row["title"][:28], len(pages), nonempty, total))

    (ROOT / "manifest_vendor_text.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest) + "\n", encoding="utf-8")
    print("\n解析完成 %d 份 -> manifest_vendor_text.jsonl" % len(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
