#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把项目同步文档（Markdown）转成排版友好的 Word .docx

用法：python scripts/md_to_docx.py <input.md> <output.docx>
依赖：python-docx
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

CN_FONT = "微软雅黑"
CODE_FONT = "Consolas"


def set_run_font(run, name=CN_FONT, size=None, bold=None, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_inline(paragraph, text, base_size=None, bold=False):
    """处理 **加粗** 与 `行内代码`"""
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = paragraph.add_run(tok[2:-2])
            set_run_font(r, size=base_size, bold=True)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = paragraph.add_run(tok[1:-1])
            set_run_font(r, name=CODE_FONT, size=(base_size or 10.5) - 0.5, bold=bold)
        else:
            r = paragraph.add_run(tok)
            set_run_font(r, size=base_size, bold=bold)


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    lines = src.read_text(encoding="utf-8").splitlines()

    doc = Document()
    # 页面边距
    for section in doc.sections:
        section.left_margin = section.right_margin = Pt(68)
        section.top_margin = section.bottom_margin = Pt(62)

    # 默认样式字体
    normal = doc.styles["Normal"]
    normal.font.name = CN_FONT
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(4)

    for hname, level in (("Heading 1", 1), ("Heading 2", 2), ("Heading 3", 3), ("Heading 4", 4)):
        st = doc.styles[hname]
        st.font.name = CN_FONT
        st.element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)

    i = 0
    in_code = False
    code_buf = []
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Pt(12)
                p.paragraph_format.space_after = Pt(6)
                for j, cl in enumerate(code_buf):
                    r = p.add_run(cl + ("\n" if j < len(code_buf) - 1 else ""))
                    set_run_font(r, name=CODE_FONT, size=8.5)
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        s = line.rstrip()
        if not s.strip():
            i += 1
            continue

        # 表格：| 表头 | ... |  +  |---|---|  分隔行
        if (s.strip().startswith("|") and i + 1 < len(lines)
                and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            rows = []
            for idx, tl in enumerate(table_lines):
                if idx == 1 and "---" in tl:
                    continue
                rows.append([c.strip() for c in tl.strip("|").split("|")])
            ncols = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=ncols)
            table.style = "Table Grid"
            for ri, row in enumerate(rows):
                for ci in range(ncols):
                    cell = table.cell(ri, ci)
                    cell.text = ""
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(0)
                    r = p.add_run(row[ci] if ci < len(row) else "")
                    set_run_font(r, size=9, bold=(ri == 0))
            doc.add_paragraph()
            continue

        # 分割线
        if s.strip() == "---":
            i += 1
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            level = len(m.group(1))
            text = re.sub(r"\*\*([^*]+)\*\*", r"\1", m.group(2)).strip()
            p = doc.add_heading(level=level)
            r = p.add_run(text)
            size = {1: 20, 2: 15, 3: 12.5, 4: 11.5}[level]
            set_run_font(r, size=size, bold=True, color=(0x1F, 0x3A, 0x5F) if level <= 2 else (0x33, 0x33, 0x33))
            p.paragraph_format.space_before = Pt(10 if level <= 2 else 6)
            p.paragraph_format.space_after = Pt(4)
            i += 1
            continue

        # 引用
        if s.lstrip().startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18)
            add_inline(p, s.lstrip()[1:].strip(), base_size=10)
            for r in p.runs:
                r.font.italic = True
            i += 1
            continue

        # 无序列表（支持缩进）
        mb = re.match(r"^(\s*)-\s+(.*)$", s)
        if mb:
            indent = len(mb.group(1).replace("\t", "  "))
            lvl = min(2, indent // 2)
            style = "List Bullet" if lvl == 0 else ("List Bullet 2" if lvl == 1 else "List Bullet 3")
            try:
                p = doc.add_paragraph(style=style)
            except Exception:
                p = doc.add_paragraph()
            add_inline(p, mb.group(2), base_size=10.5)
            i += 1
            continue

        # 有序列表
        mo = re.match(r"^(\s*)\d+\.\s+(.*)$", s)
        if mo:
            p = doc.add_paragraph(style="List Number")
            add_inline(p, mo.group(2), base_size=10.5)
            i += 1
            continue

        # 普通段落
        p = doc.add_paragraph()
        add_inline(p, s.strip(), base_size=10.5)
        i += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(dst))
    print("saved:", dst, "%.1f KB" % (dst.stat().st_size / 1024))


if __name__ == "__main__":
    main()
