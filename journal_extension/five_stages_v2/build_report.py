"""Build and render one AIEng stage report from Markdown evidence."""
import argparse
import re
from html import escape
from pathlib import Path

import pymupdf
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


PAPER = "#f4f7fa"
INK = "#182534"
NAVY = "#193748"
TEAL = "#156d69"
RULE = "#d8e3e8"
WIDTH = letter[0] - 100


def format_inline(line):
    parts = re.split(r"(\[[^\]]+\]\([^)]+\))", line)
    formatted = []
    for part in parts:
        link = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part)
        if link:
            label, target = link.groups()
            if target.startswith(("https://", "http://")):
                formatted.append(f'<a href="{escape(target, quote=True)}" color="{TEAL}">{escape(label)}</a>')
            else:
                formatted.append(f'{escape(label)} (<font face="Courier">{escape(target)}</font>)')
            continue
        safe = escape(part)
        safe = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", safe)
        safe = re.sub(r"\x60([^\x60]+)\x60", r'<font face="Courier">\1</font>', safe)
        formatted.append(safe)
    return "".join(formatted)


def styles():
    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=10.1, leading=13.2,
                          textColor=INK, spaceAfter=6, splitLongWords=True)
    return {
        "body": body,
        "title": ParagraphStyle("Title", parent=body, fontName="Helvetica-Bold", fontSize=24,
                                leading=28, textColor=NAVY, spaceAfter=14, keepWithNext=True),
        "section": ParagraphStyle("Section", parent=body, fontName="Helvetica-Bold", fontSize=12.5,
                                  leading=16, textColor=TEAL, spaceBefore=9, spaceAfter=5, keepWithNext=True),
        "tag": ParagraphStyle("Tag", parent=body, fontName="Helvetica-Bold", fontSize=8,
                              leading=11, textColor=TEAL, spaceAfter=7, keepWithNext=True),
        "list": ParagraphStyle("List", parent=body, leftIndent=13, firstLineIndent=-11,
                               spaceAfter=5),
        "cell": ParagraphStyle("Cell", parent=body, fontSize=8.7, leading=11.5, spaceAfter=0,
                               alignment=TA_LEFT),
        "header": ParagraphStyle("Header", parent=body, fontName="Helvetica-Bold", fontSize=8.2,
                                 leading=11, textColor=colors.white, spaceAfter=0, alignment=TA_LEFT),
    }


def make_table(raw, style):
    matrix = [[value.strip() for value in line.strip().strip("|").split("|")] for line in raw]
    matrix = [row for row in matrix if not all(re.fullmatch(r":?-{2,}:?", v) for v in row)]
    if len(matrix) < 2 or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("Malformed Markdown table")
    flow = [[Paragraph(format_inline(value), style["header" if i == 0 else "cell"])
             for value in row] for i, row in enumerate(matrix)]
    weighted = [max(12, min(70, max(len(row[c]) for row in matrix)))
                for c in range(len(matrix[0]))]
    minimums = [min(130, 17 + max(
        (stringWidth(word, "Helvetica-Bold" if index == 0 else "Helvetica", 8.7)
         for index, row in enumerate(matrix) for word in row[c].split()), default=16))
                for c in range(len(matrix[0]))]
    if sum(minimums) < WIDTH:
        spare = WIDTH - sum(minimums)
        sizes = [minimum + spare * weight / sum(weighted)
                 for minimum, weight in zip(minimums, weighted)]
    else:
        sizes = [WIDTH * minimum / sum(minimums) for minimum in minimums]
    table = Table(flow, colWidths=sizes, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(PAPER)]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, colors.HexColor(RULE)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 3.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
    ]))
    return table


def story_from_markdown(markdown, label, source_dir):
    style = styles()
    story = [Paragraph(f"AI ENGINEERING EXTENSION  /  STAGE {label}", style["tag"])]
    paragraph, table = [], []
    for raw in markdown.splitlines() + [""]:
        line = raw.strip()
        if line.startswith("|"):
            if paragraph:
                story.append(Paragraph(format_inline(" ".join(paragraph)), style["body"]))
                paragraph.clear()
            table.append(line)
            continue
        if table:
            story.extend((make_table(table, style), Spacer(1, 12)))
            table.clear()
        heading = re.match(r"^(#+)\s+(.+)$", line)
        bullet = re.match(r"^(?:[-*]|\d+\.)\s+(.+)$", line)
        illustration = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if heading or bullet or illustration or not line:
            if paragraph:
                story.append(Paragraph(format_inline(" ".join(paragraph)), style["body"]))
                paragraph.clear()
            if heading:
                level, content = heading.groups()
                story.append(Paragraph(format_inline(content), style["title" if len(level) == 1 else "section"]))
            elif bullet:
                story.append(Paragraph("&#8226; " + format_inline(bullet[1]), style["list"]))
            elif illustration:
                caption, relative = illustration.groups()
                path = source_dir / relative
                width, height = ImageReader(str(path)).getSize()
                factor = min(WIDTH / width, 240 / height)
                story.append(Image(str(path), width * factor, height * factor))
                story.append(Paragraph(format_inline(caption), style["cell"]))
        else:
            paragraph.append(line)
    return story


def footer(canvas, document):
    width, height = letter
    canvas.setStrokeColor(colors.HexColor(TEAL))
    canvas.setLineWidth(1.4)
    canvas.line(50, height - 36, width - 50, height - 36)
    canvas.setStrokeColor(colors.HexColor(RULE))
    canvas.setLineWidth(0.5)
    canvas.line(50, 45, width - 50, 45)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(NAVY))
    canvas.drawString(50, 30, "AIEng extension | v2 review | November 27, 2026")
    canvas.drawRightString(width - 50, 30, str(document.page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("markdown", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("stage")
    parser.add_argument("--render-dir", type=Path)
    args = parser.parse_args()
    source = args.markdown.read_text(encoding="utf-8")
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(args.pdf), pagesize=letter, leftMargin=50, rightMargin=50,
                            topMargin=52, bottomMargin=60, title=source.splitlines()[0].lstrip("# "),
                            author="AIEng extension working materials")
    doc.build(story_from_markdown(source, escape(args.stage), args.markdown.parent),
              onFirstPage=footer, onLaterPages=footer)
    with pymupdf.open(args.pdf) as pdf:
        for index, page in enumerate(pdf, 1):
            if not page.get_text().strip():
                raise ValueError(f"Empty page {index}")
            if args.render_dir:
                args.render_dir.mkdir(parents=True, exist_ok=True)
                page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25), alpha=False).save(
                    args.render_dir / f"{args.pdf.stem}-{index:02d}.png")
        print(f"{args.pdf.name}: {len(pdf)} pages")


if __name__ == "__main__":
    main()
