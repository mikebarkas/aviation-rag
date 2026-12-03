"""Parse the Instrument Flying Handbook PDF into chunks that remember where they came from.

The PDF has no bookmarks, so structure comes from the font of each text run, which pypdf
reports while extracting a page:

    48 pt                       chapter title ("The National Airspace System")
    12 pt Helvetica-Bold        heading, level 1 ("Holding Procedures")
    10 pt Helvetica-Bold        heading, level 2 ("DME Holding")
    11 pt Times-BoldItalic      heading, level 3
    10 pt Times                 body text (roman and italic)
    10 pt Helvetica             the printed page label ("7-12"), always the first run
    anything else               figure captions and chart labels, which are dropped

Every chunk keeps its chapter, heading path and printed page labels so answers can cite them.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

CHUNK_CHARS = 1500  # roughly 350 tokens: small enough to be specific, big enough to hold a rule
OVERLAP_CHARS = 200  # repeat the end of one chunk at the start of the next so no sentence is lost

# Chapters 1-11 ("7-12") and the glossary ("G-3"). Front matter and the index are skipped.
PAGE_LABEL = re.compile(r"^(\d+|G)-\d+$")

HEADING_LEVELS = {
    ("Helvetica-Bold", 12.0): 1,
    ("Helvetica-Bold", 10.0): 2,
    ("Times-BoldItalic", 11.0): 3,
}


@dataclass
class Line:
    page: str
    text: str


@dataclass
class Section:
    chapter: str
    title: str
    lines: list[Line] = field(default_factory=list)


@dataclass
class Chunk:
    chapter: str
    section: str
    page_start: str
    page_end: str
    text: str


def kind_of(font: str, size: float) -> str | int:
    """Return "chapter", "body", "other", or a heading level (1-3)."""
    if size >= 40:
        return "chapter"
    if (font, size) in HEADING_LEVELS:
        return HEADING_LEVELS[(font, size)]
    if size == 10.0 and font in ("Times-Roman", "Times-Italic", "Times-Bold"):
        return "body"
    return "other"


def page_runs(page) -> list[tuple[str | int, str]]:
    """Return (kind, text) for each text run on a page, in reading order."""
    runs = []

    def visit(text, cm, tm, font, font_size):
        # The size that ends up on paper is the font size scaled by both text matrices.
        size = font_size * tm[0] * cm[0] if tm[0] and cm[0] else font_size
        # Embedded font names carry a random prefix: "SOUMIO+Helvetica-Bold".
        name = font.get("/BaseFont", "").split("+")[-1] if font else ""
        runs.append((kind_of(name, round(size, 1)), text))

    page.extract_text(visitor_text=visit)
    return runs


def clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)  # rejoin words hyphenated across a line break
    return re.sub(r"\s+", " ", text).strip()


def parse_sections(path: Path) -> list[Section]:
    reader = PdfReader(path)
    sections: list[Section] = []
    chapter = ""
    headings: list[str] = []  # the current heading path, one entry per level

    for page in reader.pages:
        runs = page_runs(page)
        texts = [t.strip() for _, t in runs if t.strip()]
        label = texts[0] if texts else ""
        if not PAGE_LABEL.match(label):
            continue

        # A heading or chapter title can be split over several runs: join neighbours.
        groups: list[tuple[str | int, str]] = []
        for kind, text in runs:
            if groups and groups[-1][0] == kind and kind != "body":
                groups[-1] = (kind, groups[-1][1] + text)
            else:
                groups.append((kind, text))

        # A chapter's title comes after its first body text in reading order, so look for
        # it first. Text before the first heading goes in an "Introduction" section.
        for kind, text in groups:
            if kind == "chapter" and clean(text):
                chapter, headings = clean(text), []
                sections.append(Section(chapter, "Introduction"))

        for kind, text in groups:
            if isinstance(kind, int) and clean(text):
                headings = headings[: kind - 1] + [clean(text)]
                if headings == ["Introduction"] and sections and not sections[-1].lines:
                    continue  # the chapter's own "Introduction" heading; section exists
                sections.append(Section(chapter, " > ".join(headings)))
            elif kind == "body" and text.strip() and sections:
                sections[-1].lines.append(Line(label, text))

    return [s for s in sections if s.lines]


def chunk_section(section: Section) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[Line] = []
    new_lines = 0  # lines in `current` that are not overlap from the previous chunk

    def emit():
        text = clean("".join(line.text for line in current))
        chunks.append(Chunk(section.chapter, section.title, current[0].page, current[-1].page, text))

    for line in section.lines:
        current.append(line)
        new_lines += 1
        if sum(len(l.text) for l in current) >= CHUNK_CHARS:
            emit()
            # Keep the last few lines as overlap for the next chunk.
            overlap, size = [], 0
            for l in reversed(current):
                if size + len(l.text) > OVERLAP_CHARS:
                    break
                overlap.insert(0, l)
                size += len(l.text)
            current, new_lines = overlap, 0
    if new_lines:
        emit()
    return chunks


def chunk_pdf(path: Path) -> list[Chunk]:
    return [chunk for section in parse_sections(path) for chunk in chunk_section(section)]
