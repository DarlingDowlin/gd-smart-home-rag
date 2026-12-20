#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓取广东广电网络官网公开资料，生成 raw/gd + corpus/gd + manifest.jsonl

只用标准库，零第三方依赖。
用法：python scripts/fetch_gcable.py
"""
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36 Edg/158.0.0.0")
TZ = timezone(timedelta(hours=8))

# 固定页：广电产品 + 业务指南 + 公司 + 资费
SEEDS = [
    ("广电产品", "数字家庭", "https://www.gcable.com.cn/gdcp/znjj/index.html"),
    ("广电产品", "智能网关", "https://www.gcable.com.cn/gdcp/znwg/index.html"),
    ("广电产品", "广电5G", "https://www.gcable.com.cn/gdcp/gd5g/index.html"),
    ("广电产品", "特色宽带", "https://www.gcable.com.cn/gdcp/tskd/index.html"),
    ("广电产品", "高清直播", "https://www.gcable.com.cn/gdcp/gqzb/index.html"),
    ("广电产品", "谷豆系列", "https://www.gcable.com.cn/gdcp/gdxl/index.html"),
    ("广电产品", "增值点播", "https://www.gcable.com.cn/gdcp/zzdb/index.html"),
    ("广电产品", "谷豆TV", "https://www.gcable.com.cn/gdcp/gdtv/index.html"),
    ("业务指南", "U点家庭服务器", "https://www.gcable.com.cn/khfw/ywzn/udjt/index.html"),
    ("业务指南", "U点安防", "https://www.gcable.com.cn/khfw/ywzn/udaf/index.html"),
    ("业务指南", "谷豆TVAPP", "https://www.gcable.com.cn/khfw/ywzn/gdtva/index.html"),
    ("业务指南", "高清机顶盒", "https://www.gcable.com.cn/khfw/ywzn/gqjdh/index.html"),
    ("业务指南", "新数字家庭", "https://www.gcable.com.cn/khfw/ywzn/xszjt/index.html"),
    ("公司", "弘智科技", "https://www.gcable.com.cn/fzgs/hzkj/index.html"),
]

# 新闻列表页：自动找 post_*.html 链接，按关键词筛选
NEWS_LISTS = [
    ("新闻·广电动态", "https://www.gcable.com.cn/xwzx/gddt/index.html"),
    ("新闻·惠民服务", "https://www.gcable.com.cn/xwzx/hmfw/index.html"),
    ("资费公示", "https://www.gcable.com.cn/khfw/zfbz/qtyw/index.html"),
]
NEWS_KEYWORDS = ["AI", "智能", "智慧", "数字家庭", "5G", "宽带", "机顶盒", "网关",
                 "电视", "服务", "焕新", "算力", "大模型", "客服", "安防", "语音", "资费"]
NEWS_LIMIT = 12

BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "div", "section", "article"}


def fetch(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
    return raw.decode(charset, errors="replace")


class TextOf(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        elif tag == "br":
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append("\t")
        elif tag in BLOCK_TAGS:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip > 0:
            self.skip -= 1

    def handle_data(self, data):
        if self.skip == 0:
            self.out.append(data)


def tags_to_text(fragment):
    p = TextOf()
    try:
        p.feed(fragment)
    except Exception:
        pass
    text = "".join(p.out)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def div_blocks(html, word):
    """返回 class 含 word 的所有 div 的内部 HTML。"""
    pattern = re.compile(r'<div[^>]*class="[^"]*%s[^"]*"[^>]*>' % re.escape(word))
    out = []
    for m in pattern.finditer(html):
        depth = 1
        pos = m.end()
        for mm in re.finditer(r"<div\b|</div>", html[pos:]):
            depth += -1 if mm.group(0) == "</div>" else 1
            if depth == 0:
                out.append(html[m.end(): pos + mm.start()])
                break
        else:
            out.append(html[m.end():])
    return out


def find_div_block(html, word):
    """在 class 含 word 的 div 里挑文本最长的那个。"""
    blocks = div_blocks(html, word)
    if not blocks:
        return None
    return max(blocks, key=lambda b: len(tags_to_text(b)))


def clean_title(title):
    return re.sub(r"[-—–]\s*广东省广播电视网络股份有限公司官方网站.*$", "", title).strip()


def meta(html, name):
    m = re.search(r'<meta[^>]+name=["\']%s["\'][^>]+content=["\']([^"\']*)["\']' % re.escape(name), html, re.I)
    if not m:
        m = re.search(r'<meta[^>]+content=["\']([^"\']*)["\'][^>]+name=["\']%s["\']' % re.escape(name), html, re.I)
    return m.group(1).strip() if m else ""


def extract(html):
    """返回 (title, text, mode)。mode: article_con | left-content | image_only | empty"""
    title = ""
    m = re.search(r"<title>(.*?)</title>", html, re.S)
    if m:
        title = clean_title(m.group(1))

    image_only = False

    block = find_div_block(html, "article_con")
    if block is not None:
        text = tags_to_text(block)
        if len(text) >= 60:
            return title, text, "article_con"
        image_only = True  # 文章正文几乎全是图片（业务指南常见）

    # 广电产品页：正文切成多个 <div class="text-box ..."> 模块
    blocks = div_blocks(html, "text-box")
    if blocks:
        text = "\n".join(t for t in (tags_to_text(b) for b in blocks) if t)
        if len(text) >= 60:
            return title, text, "text-box"

    return title, "", "image_only" if image_only else "empty"


def make_row(doc_id, category, title, url, html, text, mode):
    slug = re.sub(r"^https?://[^/]+/", "", url)
    slug = re.sub(r"\.html$", "", slug).replace("/", "_")
    slug = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff-]", "_", slug)[:80]
    raw_path = ROOT / "raw" / "gd" / (doc_id + "_" + slug + ".html")
    text_path = ROOT / "corpus" / "gd" / (doc_id + "_" + slug + ".txt")
    published = meta(html, "PubDate")
    if not published:
        dm = re.search(r"日期：\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", html)
        if dm:
            published = dm.group(1)
    raw_path.write_text(html, encoding="utf-8")
    text_path.write_text((title + "\n\n" + text + "\n"), encoding="utf-8")
    return {
        "id": doc_id,
        "title": title,
        "category": category,
        "source_type": "gcable_official",
        "vendor": "广东广电网络",
        "url": url,
        "published_at": published,
        "fetched_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "extract_mode": mode,
        "raw_path": str(raw_path.relative_to(ROOT)).replace("\\", "/"),
        "text_path": str(text_path.relative_to(ROOT)).replace("\\", "/"),
        "chars": len(text),
    }


def main():
    rows = []
    used_urls = set()

    # 1) 固定页
    for i, (category, fallback_title, url) in enumerate(SEEDS, 1):
        doc_id = "gd-%03d" % i
        try:
            html = fetch(url)
            title, text, mode = extract(html)
            title = title or fallback_title
            row = make_row(doc_id, category, title, url, html, text, mode)
            rows.append(row)
            used_urls.add(url)
            print("[OK] %s  %-14s chars=%-5d mode=%s  %s" % (doc_id, title[:14], len(text), mode, url))
        except Exception as e:
            print("[FAIL] %s  %s  %r" % (doc_id, url, e))
        time.sleep(1.0)

    # 2) 新闻列表 -> 关键词筛选 -> 抓正文
    idx = 0
    for list_name, list_url in NEWS_LISTS:
        try:
            html = fetch(list_url)
        except Exception as e:
            print("[FAIL] news list %s  %r" % (list_url, e))
            continue
        items = []
        seen = set()
        for m in re.finditer(r'<a[^>]+href="([^"]*post_\d+\.html)"[^>]*>\s*([^<]{4,80}?)\s*</a>', html):
            href = m.group(1)
            if not href.startswith("http"):
                href = "https://www.gcable.com.cn" + href
            title = m.group(2).strip()
            if href in seen:
                continue
            seen.add(href)
            if any(k in title for k in NEWS_KEYWORDS):
                items.append((href, title))
        print("\n[%s] 关键词命中 %d 篇" % (list_name, len(items)))
        for href, title in items[:NEWS_LIMIT]:
            if href in used_urls:
                continue
            idx += 1
            doc_id = "gd-1%02d" % idx
            try:
                html = fetch(href)
                t_title, text, mode = extract(html)
                t_title = t_title or title
                row = make_row(doc_id, list_name, t_title, href, html, text, mode)
                rows.append(row)
                used_urls.add(href)
                print("[OK] %s  %-22s chars=%-5d mode=%s" % (doc_id, t_title[:22], len(text), mode))
            except Exception as e:
                print("[FAIL] %s  %s  %r" % (doc_id, href, e))
            time.sleep(1.0)

    manifest_path = ROOT / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    ok = [r for r in rows if r["chars"] >= 60 and r.get("extract_mode") != "image_only"]
    print("\n共抓取 %d 篇，其中正文可用 %d 篇，manifest -> %s" % (len(rows), len(ok), manifest_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
