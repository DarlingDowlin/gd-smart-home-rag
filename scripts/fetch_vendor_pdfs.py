#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载 2~3 份西蒙 / TP-LINK 智能家居产品手册 PDF 到 raw/vendor/，并写 manifest_vendor.jsonl

只用标准库。用法：python scripts/fetch_vendor_pdfs.py
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36 Edg/158.0.0.0")
TZ = timezone(timedelta(hours=8))

PDFS = [
    {
        "title": "Tapo 室内型摄影机使用手册",
        "vendor": "TP-LINK Tapo",
        "category": "vendor_manual",
        "url": "https://static.tp-link.com/upload/manual/2022/202207/20220719/Tapo%20%E5%AE%A4%E5%85%A7%E5%9E%8B%E6%94%9D%E5%BD%B1%E6%A9%9F%E4%BD%BF%E7%94%A8%E6%89%8B%E5%86%8A.pdf",
        "filename": "tapo_indoor_camera_manual_zh.pdf",
    },
    {
        "title": "西蒙 E6 系列产品手册",
        "vendor": "西蒙 Simon",
        "category": "vendor_manual",
        "url": "https://www.simon.com.cn/upload/files/2022/4/E6_Mix.pdf",
        "filename": "simon_e6_mix_manual.pdf",
    },
    {
        "title": "西蒙 i6 Air 产品手册",
        "vendor": "西蒙 Simon",
        "category": "vendor_manual",
        "url": "https://www.simon.com.cn/upload/files/2022/7/i6_Air.pdf",
        "filename": "simon_i6_air_manual.pdf",
    },
    {
        "title": "Tapo C225 产品数据表",
        "vendor": "TP-LINK Tapo",
        "category": "vendor_datasheet",
        "url": "https://static.tp-link.com/upload/product-overview/2024/202403/20240319/Tapo%20C225%202.0%262.6%262.8_Datasheet.pdf",
        "filename": "tapo_c225_datasheet.pdf",
    },
    {
        "title": "Tapo S505D 产品数据表",
        "vendor": "TP-LINK Tapo",
        "category": "vendor_datasheet",
        "url": "https://static.tp-link.com/upload/product-overview/2023/202305/20230509/Tapo%20S505D(US)1.0_Datasheet_V1.pdf",
        "filename": "tapo_s505d_datasheet.pdf",
    },
]


def fetch(url, timeout=90):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), resp.headers.get("Content-Type", "")


def main():
    out_dir = ROOT / "raw" / "vendor"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, item in enumerate(PDFS, 1):
        doc_id = "vd-%03d" % i
        path = out_dir / item["filename"]
        try:
            data, ctype = fetch(item["url"])
            if not data.startswith(b"%PDF"):
                raise ValueError("not a PDF, content-type=%s" % ctype)
            path.write_bytes(data)
            rows.append({
                "id": doc_id,
                "title": item["title"],
                "category": item["category"],
                "source_type": "vendor_manual",
                "vendor": item["vendor"],
                "url": item["url"],
                "fetched_at": datetime.now(TZ).isoformat(timespec="seconds"),
                "raw_path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "bytes": len(data),
            })
            print("[OK] %s  %-30s %8d bytes  -> %s" % (doc_id, item["title"], len(data), path.name))
        except Exception as e:
            print("[FAIL] %s  %s  %r" % (doc_id, item["url"], e))
        time.sleep(1.0)

    manifest = ROOT / "manifest_vendor.jsonl"
    manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print("\n共成功 %d / %d 份，manifest -> %s" % (len(rows), len(PDFS), manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
