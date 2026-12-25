"""DOCX, PDF, Markdown and BibTeX generation."""
from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from config import BASE_DIR
from database import models as m
from services.citations import Citations
from services.database_service import require_project, rows
from services.manuscript import DISPLAY_MATH, INLINE_MATH, SECTIONS, TOKEN, markdown_table

matplotlib.use("Agg")
log = logging.getLogger(__name__)
PAPER_SIZES = {"A4": (595.28, 841.89), "Letter": (612.0, 792.0)}


class Layout(BaseModel):
    """Everything a journal template can change."""
    template: str = "APA"
    citation_style: str = "APA"
    paper_size: str = Field("A4", pattern="^(A4|Letter)$")
    margin_cm: float = Field(2.54, ge=1, le=5)
    font_family: str = Field("Times New Roman", max_length=60)
    font_size: float = Field(12, ge=8, le=16)
    line_spacing: float = Field(2.0, ge=1, le=3)
    columns: int = Field(1, ge=1, le=2)
    heading_numbering: str = Field("none", pattern="^(none|decimal|roman)$")
    heading_align: str = Field("left", pattern="^(left|center)$")
    heading_size: float = Field(12, ge=8, le=24)
    reference_hanging_indent: bool = True
    reference_font_size: float = Field(12, ge=7, le=16)
    figure_placement: str = Field("inline", pattern="^(inline|end)$")
    table_style: str = Field("three-line", pattern="^(three-line|grid)$")
    table_font_size: float = Field(10, ge=6, le=14)


def templates() -> dict[str, Layout]:
    return {p.stem: Layout(**json.loads(p.read_text("utf-8"))) for p in sorted((BASE_DIR / "templates").glob("*.json"))}


def project_layout(project: m.Project) -> Layout:
    if project.layout:
        return Layout(**project.layout)
    return templates()[project.citation_style].model_copy()


@dataclass
class Block:
    kind: str  # title, heading, paragraph, item, equation, table, figure, reference
    text: str = ""
    level: int = 1
    rows: list[list[str]] | None = None
    png: bytes | None = None
    number: str = ""


@dataclass
class Document:
    title: str
    blocks: list[Block]
    layout: Layout
    markdown: str
    bibtex: str


# ---------------------------------------------------------------- assembly

def _roman(n: int) -> str:
    result = ""
    for value, symbol in ((50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= value:
            result, n = result + symbol, n - value
    return result


def build(session: Session, project_id: str, layout: Layout | None = None) -> Document:
    """Assemble the manuscript once; every output format is produced from the result."""
    project = require_project(session, project_id)
    layout = layout or project_layout(project)
    contents = {s.key: s.content.strip() for s in rows(session, m.ManuscriptSection, project_id)}
    if not any(contents.get(k) for k in ("introduction", "abstract", "methodology")):
        raise ValueError("The manuscript has no content yet.")
    results = {r.id: r for r in rows(session, m.ExperimentResult, project_id)}
    files = {f.id: f for f in rows(session, m.StoredFile, project_id, m.StoredFile.category == "figure")}
    papers = {p.number: p for p in rows(session, m.Paper, project_id)}
    full = "\n\n".join(contents.get(k, "") for k, _ in SECTIONS if k != "references")
    citations = Citations(layout.citation_style, full, papers)
    title = contents.get("title") or project.title

    blocks, markdown, tail = [Block("title", title)], [f"# {title}"], []
    counters = {"table": 0, "figure": 0, "equation": 0, "section": 0}
    placed: set[int] = set()

    def insert(result_id: int, kind: str) -> Block | None:
        result = results.get(result_id)
        if result is None or result.kind != kind or result_id in placed:
            return None
        placed.add(result_id)
        counters[kind] += 1
        label = f"{'Table' if kind == 'table' else 'Figure'} {counters[kind]}"
        if kind == "table":
            data = [result.content["columns"], *result.content["rows"]]
            return Block("table", f"{label}. {result.title}", number=label,
                         rows=[["–" if v is None else str(v) for v in r] for r in data])
        stored = files.get(result.file_id)
        return Block("figure", f"{label}. {result.title}", png=stored.data, number=label) if stored else None

    for key, default in SECTIONS:
        if key == "title" or (key != "references" and not contents.get(key)):
            continue
        if key == "references":
            entries = citations.reference_list()
            if not entries:
                continue
            blocks.append(Block("heading", "References"))
            blocks += [Block("reference", e) for e in entries]
            markdown += ["## References", "\n\n".join(entries)]
            continue
        heading = default
        if key not in ("abstract", "keywords") and layout.heading_numbering != "none":
            counters["section"] += 1
            n = counters["section"]
            heading = f"{n if layout.heading_numbering == 'decimal' else _roman(n)}. {default}"
        blocks.append(Block("heading", heading))
        text = citations.in_text(contents[key])
        if key == "results":  # computed output is always shown, even if the text did not place it
            missing = [r for r in results.values() if r.kind in ("table", "figure")
                       and not any(f"{{{{{r.kind}:{r.id}}}}}" in c for c in contents.values())]
            text += "".join(f"\n\n{{{{{r.kind}:{r.id}}}}}" for r in missing)
        section: list[Block] = []
        for block in parse_markdown(text):
            if block.kind in ("table_token", "figure_token"):
                found = insert(int(block.text), block.kind.split("_")[0])
                if found:
                    (tail if layout.figure_placement == "end" else section).append(found)
            else:
                if block.kind == "equation":
                    counters["equation"] += 1
                    block.number = f"({counters['equation']})"
                section.append(block)
        blocks += section
        markdown += [f"## {heading}", *(_block_markdown(b) for b in section)]
    if tail:
        blocks += [Block("heading", "Tables and Figures"), *tail]
        markdown += ["## Tables and Figures", *(_block_markdown(b) for b in tail)]
    return Document(title, blocks, layout, "\n\n".join(markdown) + "\n", citations.bibtex())


def parse_markdown(text: str) -> list[Block]:
    """The subset the agents are told to use: headings, lists, tables, equations and paragraphs."""
    blocks: list[Block] = []
    equations: list[str] = []

    def keep(match: re.Match) -> str:
        equations.append(match.group()[2:-2].strip())
        return f"\n\n\x00{len(equations) - 1}\x00\n\n"

    text = DISPLAY_MATH.sub(keep, text)
    text = TOKEN.sub(lambda t: f"\n\n{t.group()}\n\n", text)
    for part in re.split(r"\n\s*\n", text):
        lines = [line.rstrip() for line in part.strip().splitlines()]
        if not lines:
            continue
        token = TOKEN.fullmatch(part.strip())
        if token:
            blocks.append(Block(f"{token[1]}_token", token[2]))
            continue
        if re.fullmatch("\x00\\d+\x00", part.strip()):
            blocks.append(Block("equation", equations[int(part.strip()[1:-1])]))
            continue
        paragraph: list[str] = []

        def flush() -> None:
            if paragraph:
                blocks.append(Block("paragraph", " ".join(paragraph)))
                paragraph.clear()

        index = 0
        while index < len(lines):
            line = lines[index].strip()
            heading = re.match(r"(#{1,6})\s+(.*)", line)
            item = re.match(r"(?:([-*•])|(\d+)[.)])\s+(.*)", line)
            if line.startswith("|") and index + 1 < len(lines) and re.match(r"\s*\|[\s:|-]+\|\s*$", lines[index + 1]):
                flush()
                table = [_cells(line)]
                index += 2
                while index < len(lines) and lines[index].strip().startswith("|"):
                    table.append((_cells(lines[index]) + [""] * len(table[0]))[:len(table[0])])
                    index += 1
                blocks.append(Block("table", rows=table))
                continue
            if heading:
                flush()
                blocks.append(Block("heading", heading[2], level=2 if len(heading[1]) <= 3 else 3))
            elif item:
                flush()
                blocks.append(Block("item", item[3], number=f"{item[2]}." if item[2] else "•"))
            elif line:
                paragraph.append(line)
            index += 1
        flush()
    return blocks


def _cells(line: str) -> list[str]:
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def _block_markdown(b: Block) -> str:
    if b.kind == "heading":
        return f"{'#' * (b.level + 1)} {b.text}"
    if b.kind == "item":
        return f"{'-' if b.number == '•' else b.number} {b.text}"
    if b.kind == "equation":
        return f"$$\n{b.text}\n$$"
    if b.kind == "table":
        return (f"**{b.text}**\n\n" if b.text else "") + markdown_table({"columns": b.rows[0], "rows": b.rows[1:]})
    if b.kind == "figure":
        return f"*{b.text}* (see the Word or PDF version for the image)"
    return b.text


def inline_runs(text: str) -> list[tuple[str, str]]:
    """Split into (style, text); style is '', 'b', 'i', 'bi' or 'math'."""
    runs: list[tuple[str, str]] = []
    pattern = re.compile(INLINE_MATH.pattern + r"|\*\*\*(.+?)\*\*\*|\*\*(.+?)\*\*|(?<![\w*])\*(?!\s)([^*]+?)\*(?!\w)|`([^`]+)`")
    position = 0
    for match in pattern.finditer(text):
        if match.start() > position:
            runs.append(("", text[position:match.start()]))
        for style, value in zip(("math", "bi", "b", "i", ""), match.groups()):
            if value is not None:
                runs.append((style, value))
        position = match.end()
    if position < len(text):
        runs.append(("", text[position:]))
    return runs


def equation_png(latex: str, size: float = 12) -> bytes | None:
    """Render with matplotlib; None when the expression uses unsupported commands."""
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties

    buffer = io.BytesIO()
    try:
        mathtext.math_to_image(f"${latex}$", buffer, prop=FontProperties(size=size, math_fontfamily="stix"), dpi=300, format="png")
        return buffer.getvalue()
    except Exception:
        log.warning("An equation could not be rendered as an image and is shown as LaTeX.")
        return None


# ---------------------------------------------------------------- DOCX

def _omml(latex: str) -> Any | None:
    """Native, editable Word equation."""
    try:
        import latex2mathml.converter
        import mathml2omml
        from docx.oxml import parse_xml

        xml = mathml2omml.convert(latex2mathml.converter.convert(latex))
        # The library closes this element with the wrong name for accents such as \\bar.
        xml = re.sub(r"(<m:groupChrPr>(?:<[^<>]+/>)*)</m:groupChr>", r"\1</m:groupChrPr>", xml)
        if "xmlns:m=" not in xml:
            xml = xml.replace("<m:oMath", '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
                              ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"', 1)
        return parse_xml(xml)
    except Exception:
        log.warning("An equation could not be converted to Word format.")
        return None


def to_docx(document: Document) -> bytes:
    import docx
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Emu, Pt, RGBColor

    layout, word = document.layout, docx.Document()
    width, height = PAPER_SIZES[layout.paper_size]

    def set_font(style: Any, size: float) -> None:
        style.font.name, style.font.size = layout.font_family, Pt(size)
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(attribute), layout.font_family)
        for attribute in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            fonts.attrib.pop(qn(attribute), None)

    set_font(word.styles["Normal"], layout.font_size)
    word.styles["Normal"].paragraph_format.line_spacing = layout.line_spacing
    word.styles["Normal"].paragraph_format.space_after = Pt(6)
    for name, size in (("Title", layout.heading_size + 6), ("Heading 1", layout.heading_size + 1),
                       ("Heading 2", layout.heading_size), ("Heading 3", layout.heading_size), ("Caption", layout.table_font_size)):
        style = word.styles[name]
        set_font(style, size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.bold, style.font.italic = name != "Caption", name == "Heading 3"
    border = word.styles["Title"].element.pPr.find(qn("w:pBdr"))
    if border is not None:
        word.styles["Title"].element.pPr.remove(border)

    def setup(section: Any, columns: int) -> None:
        section.page_width, section.page_height = Pt(width), Pt(height)
        section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Cm(layout.margin_cm)
        cols = section._sectPr.find(qn("w:cols"))
        if cols is None:
            cols = OxmlElement("w:cols")
            section._sectPr.append(cols)
        cols.set(qn("w:num"), str(columns))
        cols.set(qn("w:space"), "360")

    def fill(paragraph: Any, text: str, size: float | None = None) -> None:
        for style, value in inline_runs(text):
            if style == "math":
                equation = _omml(value)
                if equation is not None:
                    paragraph._p.append(equation)
                    continue
            run = paragraph.add_run(value)
            run.bold, run.italic = "b" in style and style != "math" or None, "i" in style or None
            if size:
                run.font.size = Pt(size)

    setup(word.sections[0], 1)
    column_width = (width - 2 * layout.margin_cm * 28.3465 - (18 if layout.columns == 2 else 0)) / layout.columns
    for block in document.blocks:
        if block.kind == "title":
            fill(word.add_paragraph(style="Title"), block.text)
            word.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if layout.columns == 2:
                setup(word.add_section(WD_SECTION.CONTINUOUS), 2)
        elif block.kind == "heading":
            paragraph = word.add_paragraph(style=f"Heading {block.level}")
            fill(paragraph, block.text)
            if block.level == 1 and layout.heading_align == "center":
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif block.kind == "paragraph":
            paragraph = word.add_paragraph()
            fill(paragraph, block.text)
            if layout.columns == 2:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif block.kind in ("item", "reference"):
            paragraph = word.add_paragraph()
            hanging = block.kind == "item" or layout.reference_hanging_indent
            if hanging:
                paragraph.paragraph_format.left_indent, paragraph.paragraph_format.first_line_indent = Cm(0.9), Cm(-0.9)
            if block.kind == "item":
                paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
                paragraph.add_run(f"{block.number}\t")
            fill(paragraph, block.text, layout.reference_font_size if block.kind == "reference" else None)
        elif block.kind == "equation":
            paragraph = word.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            equation = _omml(block.text)
            if equation is not None:
                paragraph._p.append(equation)
            else:
                image = equation_png(block.text, layout.font_size)
                paragraph.add_run().add_picture(io.BytesIO(image)) if image else paragraph.add_run(block.text)
            paragraph.add_run(f"\u2003{block.number}")
        elif block.kind == "table":
            if block.text:
                caption = word.add_paragraph(style="Caption")
                fill(caption, block.text)
                caption.paragraph_format.keep_with_next = True
            table = word.add_table(len(block.rows), len(block.rows[0]))
            table.style = "Table Grid" if layout.table_style == "grid" else "Normal Table"
            for r, row in enumerate(block.rows):
                for c, value in enumerate(row):
                    paragraph = table.cell(r, c).paragraphs[0]
                    paragraph.paragraph_format.line_spacing, paragraph.paragraph_format.space_after = 1, Pt(2)
                    fill(paragraph, value, layout.table_font_size)
                    if r == 0:
                        for run in paragraph.runs:
                            run.bold = True
                    if layout.table_style == "three-line":
                        _cell_borders(table.cell(r, c), top=r == 0, bottom=r in (0, len(block.rows) - 1))
            header = OxmlElement("w:tblHeader")
            table.rows[0]._tr.get_or_add_trPr().append(header)
            word.add_paragraph().paragraph_format.space_after = Pt(4)
        elif block.kind == "figure":
            paragraph = word.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            picture = paragraph.add_run().add_picture(io.BytesIO(block.png))
            limit = Pt(min(column_width, 430))
            if picture.width > limit:
                picture.height, picture.width = Emu(int(picture.height * limit / picture.width)), limit
            caption = word.add_paragraph(style="Caption")
            fill(caption, block.text)
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER

    footer = word.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, value in (("begin", None), (None, "PAGE"), ("end", None)):
        run = footer.add_run()
        element = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            element.set(qn("w:fldCharType"), kind)
        else:
            element.text = value
        run._r.append(element)
    word.core_properties.title, word.core_properties.author = document.title[:250], ""
    buffer = io.BytesIO()
    word.save(buffer)
    return buffer.getvalue()


def _cell_borders(cell: Any, top: bool, bottom: bool) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    borders = OxmlElement("w:tcBorders")
    for name, active in (("top", top), ("bottom", bottom)):
        if active:
            edge = OxmlElement(f"w:{name}")
            for key, value in (("val", "single"), ("sz", "8"), ("color", "000000")):
                edge.set(qn(f"w:{key}"), value)
            borders.append(edge)
    cell._tc.get_or_add_tcPr().append(borders)


# ---------------------------------------------------------------- PDF

@lru_cache
def _pdf_font(family: str) -> str:
    """Register a Unicode font. Falls back to DejaVu, which matplotlib always ships."""
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    sans = family.lower() in {"arial", "helvetica", "calibri", "verdana"}
    bundled = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    base = "DejaVuSans" if sans else "DejaVuSerif"
    italic = "Oblique" if sans else "Italic"
    choices = [[bundled / f"{base}{s}.ttf" for s in ("", "-Bold", f"-{italic}", f"-Bold{italic}")]]
    system = {"times new roman": "times", "arial": "arial", "calibri": "calibri"}.get(family.lower())
    if system:
        suffixes = ("", "b", "i", "z") if system == "calibri" else ("", "bd", "i", "bi")
        choices.insert(0, [Path("C:/Windows/Fonts") / f"{system}{s}.ttf" for s in suffixes])
    files = next(c for c in choices if all(f.exists() for f in c))
    name = re.sub(r"\W", "", family) or "Body"
    for index, (suffix, file) in enumerate(zip(("", "-B", "-I", "-BI"), files)):
        pdfmetrics.registerFont(TTFont(name + suffix, str(file)))
        addMapping(name, index & 1, index >> 1, name + suffix)
    return name


def to_pdf(document: Document) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (
        BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageTemplate, Paragraph, Spacer, Table, TableStyle,
    )

    layout, font = document.layout, _pdf_font(document.layout.font_family)
    width, height = PAPER_SIZES[layout.paper_size]
    margin, gap = layout.margin_cm * 28.3465, 18
    column = (width - 2 * margin - gap * (layout.columns - 1)) / layout.columns
    size, leading = layout.font_size, layout.font_size * 1.2 * (1 + (layout.line_spacing - 1) * 0.8)
    base = ParagraphStyle("body", fontName=font, fontSize=size, leading=leading, spaceAfter=6, splitLongWords=1,
                          alignment=TA_JUSTIFY if layout.columns == 2 else TA_LEFT)
    title = ParagraphStyle("title", base, fontName=f"{font}-B", fontSize=layout.heading_size + 6,
                           leading=(layout.heading_size + 6) * 1.25, alignment=TA_CENTER, spaceAfter=14)
    heads = {n: ParagraphStyle(f"h{n}", base, fontName=f"{font}-{'B' if n < 3 else 'BI'}", leading=(layout.heading_size + 1) * 1.3,
                               fontSize=layout.heading_size + (n == 1), spaceBefore=10, keepWithNext=1,
                               alignment=TA_CENTER if n == 1 and layout.heading_align == "center" else TA_LEFT) for n in (1, 2, 3)}
    item = ParagraphStyle("item", base, leftIndent=18, bulletIndent=2)
    hanging = layout.reference_hanging_indent
    reference = ParagraphStyle("reference", base, fontSize=layout.reference_font_size, leading=layout.reference_font_size * 1.3,
                               leftIndent=18 if hanging else 0, firstLineIndent=-18 if hanging else 0, alignment=TA_LEFT)
    caption = ParagraphStyle("caption", base, fontSize=layout.table_font_size, leading=layout.table_font_size * 1.3, alignment=TA_LEFT)
    cell = ParagraphStyle("cell", caption, spaceAfter=0, wordWrap="LTR")
    images: list[io.BytesIO] = []

    def rich(text: str, points: float) -> str:
        parts = []
        for style, value in inline_runs(text):
            if style == "math":
                parts.append(_inline_math(value, points))
                continue
            value = escape(value)
            for tag in style:
                value = f"<{tag}>{value}</{tag}>"
            parts.append(value)
        return "".join(parts)

    def picture(png: bytes, limit: float, dpi: float) -> Image:
        buffer = io.BytesIO(png)
        images.append(buffer)
        w, h = ImageReader(io.BytesIO(png)).getSize()
        w, h = w * 72 / dpi, h * 72 / dpi
        scale = min(1, limit / w, (height - 2 * margin) * 0.75 / h)
        return Image(buffer, w * scale, h * scale)

    story: list[Any] = []
    for block in document.blocks:
        if block.kind == "title":
            story.append(Paragraph(rich(block.text, title.fontSize), title))
            story.append(NextPageTemplate("later"))
        elif block.kind == "heading":
            story.append(Paragraph(rich(block.text, layout.heading_size), heads[block.level]))
        elif block.kind == "paragraph":
            story.append(Paragraph(rich(block.text, size), base))
        elif block.kind == "item":
            story.append(Paragraph(rich(block.text, size), item, bulletText=block.number))
        elif block.kind == "reference":
            story.append(Paragraph(rich(block.text, layout.reference_font_size), reference))
        elif block.kind == "equation":
            png = equation_png(block.text, size)
            body = picture(png, column - 36, 300) if png else Paragraph(escape(block.text), base)
            row = Table([["", body, Paragraph(block.number, base)]], colWidths=[18, column - 54, 36])
            row.setStyle(TableStyle([("ALIGN", (1, 0), (1, 0), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
            story.append(row)
        elif block.kind == "table":
            data = [[Paragraph(f"<b>{rich(v, layout.table_font_size)}</b>" if r == 0 else rich(v, layout.table_font_size), cell)
                     for v in row] for r, row in enumerate(block.rows)]
            table = Table(data, colWidths=_column_widths(block.rows, column, layout.table_font_size), repeatRows=1)
            lines = [("GRID", (0, 0), (-1, -1), 0.5, colors.black)] if layout.table_style == "grid" else [
                ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black)]
            table.setStyle(TableStyle([*lines, ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
                                       ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
            if block.text:
                story.append(Paragraph(rich(block.text, layout.table_font_size), ParagraphStyle("tc", caption, keepWithNext=1)))
            story += [table, Spacer(1, 10)]
        elif block.kind == "figure":
            centred = ParagraphStyle("fc", caption, alignment=TA_CENTER)
            story.append(KeepTogether([picture(block.png, min(column, 430), 200), Spacer(1, 4),
                                       Paragraph(rich(block.text, layout.table_font_size), centred), Spacer(1, 6)]))

    def page_number(canvas: Any, _doc: Any) -> None:
        canvas.setFont(font, 9)
        canvas.drawCentredString(width / 2, margin / 2, str(canvas.getPageNumber()))

    def frames(top: float) -> list[Frame]:
        return [Frame(margin + i * (column + gap), margin, column, height - 2 * margin - top, 0, 0, 0, 0)
                for i in range(layout.columns)]

    templates_ = [PageTemplate("first", frames(0), page_number), PageTemplate("later", frames(0), page_number)]
    if layout.columns == 2:  # the title spans both columns on page one
        heading = Paragraph(rich(document.title, title.fontSize), title)
        needed = heading.wrap(width - 2 * margin, height)[1] + title.spaceAfter
        templates_[0] = PageTemplate("first", [Frame(margin, height - margin - needed, width - 2 * margin, needed, 0, 0, 0, 0),
                                               *frames(needed)], page_number)
    buffer = io.BytesIO()
    BaseDocTemplate(buffer, pagesize=(width, height), pageTemplates=templates_, title=document.title,
                    author="").build(story)
    return buffer.getvalue()


def _column_widths(data: list[list[str]], total: float, points: float) -> list[float]:
    """Give each column room for its longest word, then share the rest by content length."""
    columns = list(zip(*data))
    words = [max((len(w) for v in c for w in v.split()), default=1) * points * 0.6 + 8 for c in columns]
    if sum(words) >= total:
        return [total * w / sum(words) for w in words]
    weights = [min(max(max(len(v) for v in c), 5), 40) for c in columns]
    return [w + (total - sum(words)) * k / sum(weights) for w, k in zip(words, weights)]


_SYMBOLS = {r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε", r"\theta": "θ", r"\lambda": "λ",
            r"\mu": "μ", r"\pi": "π", r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ", r"\omega": "ω", r"\eta": "η", r"\rho": "ρ",
            r"\Delta": "Δ", r"\Sigma": "Σ", r"\sum": "Σ", r"\times": "×", r"\cdot": "·", r"\pm": "±", r"\leq": "≤", r"\le": "≤",
            r"\geq": "≥", r"\ge": "≥", r"\neq": "≠", r"\approx": "≈", r"\infty": "∞", r"\in": "∈", r"\%": "%"}


def _inline_math(latex: str, points: float) -> str:
    """Simple inline maths as text with sub/superscripts; anything complex as LaTeX source."""
    text = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}", r"\1", latex)
    for command in sorted(_SYMBOLS, key=len, reverse=True):
        text = re.sub(re.escape(command) + r"(?![A-Za-z])", _SYMBOLS[command], text)
    if "\\" in text:
        return f"<i>{escape(latex)}</i>"
    text = escape(text)
    text = re.sub(r"_(?:\{([^{}]*)\}|(\w))", lambda k: f"<sub>{k[1] or k[2]}</sub>", text)
    text = re.sub(r"\^(?:\{([^{}]*)\}|(\w))", lambda k: f"<super>{k[1] or k[2]}</super>", text)
    return f"<i>{text.replace('{', '').replace('}', '')}</i>"


EXPORTS = {
    "docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", to_docx),
    "pdf": ("application/pdf", to_pdf),
    "md": ("text/markdown", lambda d: d.markdown.encode()),
    "bib": ("application/x-bibtex", lambda d: d.bibtex.encode()),
}


def export(session: Session, project_id: str, formats: tuple[str, ...] = ("docx", "pdf", "md", "bib"),
           layout: Layout | None = None) -> dict[str, m.StoredFile]:
    """Generate and store files, after checking that each one can be opened again."""
    from services.database_service import save_file

    document = build(session, project_id, layout)
    stem = f"{project_id}_{re.sub(r'[^A-Za-z0-9]+', '_', document.title)[:60].strip('_')}"
    created = {}
    for name in formats:
        mime, generate = EXPORTS[name]
        data = generate(document)
        _check(name, data)
        created[name] = save_file(session, project_id, "export", f"{stem}.{name}", mime, data)
    return created


def _check(name: str, data: bytes) -> None:
    if name == "docx":
        import docx

        ok = bool(docx.Document(io.BytesIO(data)).paragraphs)
    elif name == "pdf":
        import pymupdf

        with pymupdf.open(stream=data, filetype="pdf") as opened:
            ok = opened.page_count > 0
    else:
        ok = name == "bib" or bool(data.strip())  # a paper without citations has an empty .bib file
    if not ok:
        raise ValueError(f"The generated {name} file is empty.")



def response_docx(markdown: str) -> bytes:
    """A plain letter from Markdown, used for the response to reviewers."""
    title, _, body = markdown.partition("\n")
    layout = Layout(line_spacing=1.15, font_size=11)
    return to_docx(Document(title.lstrip("# "), [Block("title", title.lstrip("# ")), *parse_markdown(body)], layout, markdown, ""))
