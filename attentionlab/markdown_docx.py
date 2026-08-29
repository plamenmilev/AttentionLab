"""Markdown → .docx с типография, еднаква с останалите файлове по дисертацията.

Използва се за документите, които се пишат на markdown, но се предават като
Word — например пътната карта на експериментите. Настройките на шрифтовете и
заглавията съвпадат с тези в `dissertation_export`, за да не изглеждат двата
документа като от различни проекти.

Обхваща само конструкциите, които тези документи наистина ползват: заглавия до
трето ниво, абзаци с удебеляване/курсив/код, таблици с шапка, водещи и
номерирани списъци, цитат и хоризонтална черта. Нарочно не е общ конвертор —
по-полезно е да покрива добре наличното, отколкото зле всичко.

Пуска се така:

    python -m attentionlab.markdown_docx "пътна карта.md" "пътна карта.docx"

Ако изходът се пропусне, се пише до същото име с разширение `.docx`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .console import writable_console

BODY_FONT = "Georgia"
MONO_FONT = "Consolas"
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)
MUTED = RGBColor(0x55, 0x55, 0x55)

INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)")


def build(source: Path, target: Path) -> None:
    document = Document()
    _styles(document)

    lines = source.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()

        if not line.strip():
            index += 1
            continue

        # Таблица: разпознава се по разделителния ред под шапката.
        if line.startswith("|") and index + 1 < len(lines) and _is_rule(lines[index + 1]):
            block = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                block.append(lines[index].strip())
                index += 1
            _table(document, block)
            continue

        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            _heading(document, line.lstrip("#").strip(), level)
            index += 1
            continue

        if line.strip() in ("---", "***", "___"):
            # Нова страница само пред главните раздели (едно „#“). Пред всичко
            # останало разделителят е тънка черта: с по един експеримент на
            # страница документът щеше да е предимно празно място.
            following = next(
                (l for l in lines[index + 1:] if l.strip()), ""
            )
            if re.match(r"^#\s", following):
                document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            else:
                _rule(document)
            index += 1
            continue

        if line.startswith(">"):
            paragraph = document.add_paragraph(style="Quote")
            _runs(paragraph, line.lstrip("> ").strip())
            index += 1
            continue

        if re.match(r"^\s*[-*]\s+", line):
            paragraph = document.add_paragraph(style="List Bullet")
            _runs(paragraph, re.sub(r"^\s*[-*]\s+", "", line))
            index += 1
            continue

        if re.match(r"^\s*\d+\.\s+", line):
            paragraph = document.add_paragraph(style="List Number")
            _runs(paragraph, re.sub(r"^\s*\d+\.\s+", "", line))
            index += 1
            continue

        # Обикновен абзац: слепва продължаващите редове, защото в markdown
        # пренасянето е козметично, а в Word би станало нов абзац.
        block = [line]
        index += 1
        while index < len(lines) and lines[index].strip() and not _breaks(lines[index]):
            block.append(lines[index].strip())
            index += 1
        paragraph = document.add_paragraph()
        _runs(paragraph, " ".join(block))

    target.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(target))


def _breaks(line: str) -> bool:
    """Ред, който започва нов блок и затова прекъсва абзаца."""
    stripped = line.strip()
    return (
        stripped.startswith(("#", "|", ">", "---", "***", "___"))
        or bool(re.match(r"^\s*[-*]\s+", line))
        or bool(re.match(r"^\s*\d+\.\s+", line))
    )


def _is_rule(line: str) -> bool:
    return bool(re.fullmatch(r"\|[\s:|-]+\|", line.strip()))


def _styles(document: Document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    # Кирилицата се управлява от отделен атрибут; без него Word подменя шрифта.
    normal.element.rPr.rFonts.set(qn("w:cs"), BODY_FONT)

    for name, size, colour, before in (
        ("Heading 1", 18, ACCENT, 20),
        ("Heading 2", 14, ACCENT, 16),
        ("Heading 3", 11.5, ACCENT, 12),
    ):
        style = document.styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.color.rgb = colour
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True

    for section in document.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.4)
        section.right_margin = Cm(2.4)


def _rule(document) -> None:
    """Тънка черта през долната граница на празен абзац."""
    from docx.oxml import OxmlElement

    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(10)
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:color"), "C8C8C8")
    borders.append(bottom)
    paragraph._p.get_or_add_pPr().append(borders)


def _heading(document: Document, text: str, level: int) -> None:
    paragraph = document.add_heading(level=min(level, 3))
    _runs(paragraph, text, heading=True)


def _runs(paragraph, text: str, *, heading: bool = False) -> None:
    """Разбива текста на удебелени, курсивни и кодови части."""
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            run = paragraph.add_run(piece[2:-2])
            run.bold = True
        elif piece.startswith("`") and piece.endswith("`"):
            run = paragraph.add_run(piece[1:-1])
            run.font.name = MONO_FONT
            run.font.size = Pt(9.5)
            run.font.color.rgb = MUTED
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            run = paragraph.add_run(piece[1:-1])
            run.italic = True
        else:
            run = paragraph.add_run(piece)
        if not heading:
            run.font.name = run.font.name or BODY_FONT


def _table(document, block: list[str]) -> None:
    rows = [
        [cell.strip() for cell in row.strip().strip("|").split("|")]
        for row in block
        if not _is_rule(row)
    ]
    if not rows:
        return
    width = len(rows[0])
    rows = [r for r in rows if len(r) == width]

    table = document.add_table(rows=0, cols=width)
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for position, values in enumerate(rows):
        cells = table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(2)
            _runs(paragraph, value)
            for run in paragraph.runs:
                run.font.size = Pt(9)
                if position == 0:
                    run.bold = True
            # Числовите колони се четат по-лесно подравнени вдясно.
            if position > 0 and re.fullmatch(r"[−+\-]?[\d\s.,%×]+", value or ""):
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    document.add_paragraph()


def main(argv: list[str] | None = None) -> int:
    writable_console()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        # Кратка подсказка вместо целия docstring: конзолата под Windows е с
        # кодиране cp1251 и се спъва в знаци като „→“.
        print("употреба: python -m attentionlab.markdown_docx <вход.md> [изход.docx]")
        return 2

    source = Path(argv[0])
    if not source.exists():
        print(f"няма такъв файл: {source}")
        return 1

    target = Path(argv[1]) if len(argv) > 1 else source.with_suffix(".docx")
    build(source, target)
    size = target.stat().st_size / 1024
    print(f"{target}  ({size:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
