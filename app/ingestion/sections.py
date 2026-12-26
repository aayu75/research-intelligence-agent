"""Heading detection and section building from font and layout cues."""

from __future__ import annotations

import re

from .models import Section, TextBlock

TITLE_SIZE_RATIO = 1.3  # title font must be >= 1.3x body font (ACL titles are ~1.4x)
HEADING_SIZE_DELTA = 0.8  # heading font must be >= body + 0.8pt (or bold)

# Table cells are often bold and short, so they look like headings. Two guards:
MAX_UNNUMBERED_HEADINGS_PER_PAGE = 8  # more than this on one page means a table
CELL_MAX_CHARS = 60  # a "row neighbour" is another short block on the same line...
CELL_MAX_GAP = 80.0  # ...and horizontally close (points)

# Numbering such as "3", "3.1", "3.1.2", "IV." or "A." (letters/romans need a dot or paren,
# otherwise "A Study of..." would look numbered).
_NUM_PREFIX = re.compile(r"^(?:(?P<arabic>\d+(?:\.\d+)*)\.?|(?P<roman>[IVXLC]+)[.)]|(?P<letter>[A-Z])[.)])\s+")
_CAPTION = re.compile(r"^(fig(ure)?|table|algorithm|listing)\.?\s*\d", re.IGNORECASE)

_CANONICAL: list[tuple[str, str]] = [
    ("abstract", r"abstract"),
    ("introduction", r"introduction"),
    ("related_work", r"related works?|background|literature review|prior work|related work and background|background and related work"),
    ("methods", r"methods?|methodology|approach|proposed (?:method|approach)|materials and methods"),
    ("experiments", r"experiments?|experimental (?:setup|settings?|evaluation)|evaluation"),
    ("results", r"results?|results and (?:discussion|analysis)|experimental results|experiments and results|findings"),
    ("discussion", r"discussion|analysis"),
    ("limitations", r"limitations?|threats to validity|limitations and future work"),
    ("future_work", r"future work|future directions"),
    ("conclusion", r"conclusions?|concluding remarks|conclusions? and future work"),
    ("acknowledgments", r"acknowledg(?:e)?ments?"),
    ("references", r"references|bibliography"),
    ("appendix", r"appendix.*|appendices|supplementary (?:material|information)"),
]
_CANONICAL_RE = [(name, re.compile(pattern)) for name, pattern in _CANONICAL]


def strip_numbering(title: str) -> str:
    return _NUM_PREFIX.sub("", title.strip(), count=1)


def is_numbered(title: str) -> bool:
    return bool(_NUM_PREFIX.match(title.strip()))


def canonical_name(title: str) -> str | None:
    """Map a heading to a standard section name, or None if not recognised."""
    bare = strip_numbering(title).lower().strip(" :.\u2013-")
    for name, pattern in _CANONICAL_RE:
        if pattern.fullmatch(bare):
            return name
    return None


def heading_level(title: str) -> int:
    match = _NUM_PREFIX.match(title.strip())
    if not match:
        return 1
    if match.group("arabic"):
        return match.group("arabic").count(".") + 1
    if match.group("letter"):
        return 2
    return 1


def looks_like_heading(
    text: str, n_lines: int, font_size: float, is_bold: bool, body_size: float
) -> bool:
    """Cheap per-block test; document-level cleanup happens in finalize_structure."""
    if n_lines > 2 or not 3 <= len(text) <= 120:
        return False
    if not any(ch.isalpha() for ch in text) or _CAPTION.match(text):
        return False
    stands_out = is_bold or font_size >= body_size + HEADING_SIZE_DELTA
    if canonical_name(text):
        return stands_out or text.isupper()
    numbered = is_numbered(text)
    if numbered and text.isupper() and len(strip_numbering(text)) >= 4:
        return True  # small-caps styles (ICLR): "3 SELF-RAG: LEARNING TO ..." is not bold
    if text.endswith((".", ",", ";", ":")) or len(text.split()) > (20 if numbered else 14):
        return False
    return stands_out


def finalize_structure(
    pages: list[tuple[int, list[TextBlock]]],
    body_size: float,
    toc: list[tuple[str, int]] | None = None,
) -> tuple[list[Section], str | None]:
    """Resolve title and front matter, then build sections.

    toc: the PDF's own bookmarks as (title, page); a block matching a bookmark on its
    page is a heading no matter how it is styled. Mutates block.kind in place.
    Returns (sections, detected_title).
    """
    title = _mark_title(pages, body_size)
    _demote_front_matter(pages)
    _demote_table_cells(pages)
    if toc:
        _promote_toc_headings(pages, toc)
    return _build_sections(pages), title


def _toc_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", strip_numbering(text).lower())


def _promote_toc_headings(pages: list[tuple[int, list[TextBlock]]], toc: list[tuple[str, int]]) -> None:
    wanted: dict[int, set[str]] = {}
    for title, page in toc:
        key = _toc_key(title)
        if key and page >= 1:
            wanted.setdefault(page, set()).add(key)
    for page_number, blocks in pages:
        keys = wanted.get(page_number)
        if not keys:
            continue
        for block in blocks:
            if block.kind == "body" and len(block.text) <= 150 and _toc_key(block.text) in keys:
                block.kind = "heading"


def _mark_title(pages: list[tuple[int, list[TextBlock]]], body_size: float) -> str | None:
    if not pages:
        return None
    blocks = pages[0][1]
    candidates = [
        b for b in blocks
        if b.font_size >= body_size * TITLE_SIZE_RATIO and len(b.text) <= 300
    ]
    if not candidates:
        return None
    biggest = max(b.font_size for b in candidates)
    # Take the first contiguous run of blocks at the biggest size (multi-block titles).
    run: list[TextBlock] = []
    for block in blocks:
        if block in candidates and block.font_size == biggest:
            run.append(block)
        elif run:
            break
    for block in run:
        block.kind = "title"
    return " ".join(b.text for b in run)


def _demote_front_matter(pages: list[tuple[int, list[TextBlock]]]) -> None:
    """Authors, affiliations etc. often look like headings; they come before the
    first recognised section on page 1, so demote unnumbered, unrecognised ones."""
    first_has_canonical = any(
        b.kind == "heading" and canonical_name(b.text)
        for _, blocks in pages
        for b in blocks
    )
    if not first_has_canonical or not pages:
        return
    for block in pages[0][1]:
        if block.kind == "heading" and canonical_name(block.text):
            break
        if block.kind == "heading" and not is_numbered(block.text):
            block.kind = "body"


def _is_row_neighbour(block: TextBlock, other: TextBlock) -> bool:
    """True if `other` is a short block on the same text line and close by (a table row)."""
    if len(other.text) > CELL_MAX_CHARS:
        return False
    x0, y0, x1, y1 = block.bbox
    a0, b0, a1, b1 = other.bbox
    shorter = min(y1 - y0, b1 - b0)
    if shorter <= 0 or (min(y1, b1) - max(y0, b0)) / shorter < 0.6:
        return False
    return max(0.0, a0 - x1, x0 - a1) <= CELL_MAX_GAP


def _demote_table_cells(pages: list[tuple[int, list[TextBlock]]]) -> None:
    """Bold table cells ('Wiki', 'Method', 'Recall@10') must not become sections.

    Numbered headings are never touched. Unnumbered ones are demoted when a page has
    too many of them (a big table) or when they sit in a row with other short blocks.
    """
    for _, blocks in pages:
        candidates = [b for b in blocks if b.kind == "heading" and not is_numbered(b.text)]
        if len(candidates) > MAX_UNNUMBERED_HEADINGS_PER_PAGE:
            for block in candidates:
                block.kind = "body"
            continue
        for block in candidates:
            if any(_is_row_neighbour(block, other) for other in blocks if other is not block):
                block.kind = "body"


def _build_sections(pages: list[tuple[int, list[TextBlock]]]) -> list[Section]:
    # (page_number, index_in_page, block) for every heading, in reading order
    headings = [
        (page_number, idx, block)
        for page_number, blocks in pages
        for idx, block in enumerate(blocks)
        if block.kind == "heading"
    ]
    last_page = pages[-1][0] if pages else 1
    sections: list[Section] = []
    for i, (page_number, _, block) in enumerate(headings):
        if i + 1 < len(headings):
            next_page, next_idx, _ = headings[i + 1]
            # If the next heading opens its page, this section ended on the previous page.
            page_end = next_page if next_idx > 0 else next_page - 1
            page_end = max(page_end, page_number)
        else:
            page_end = last_page
        sections.append(
            Section(
                title=block.text,
                canonical=canonical_name(block.text),
                level=heading_level(block.text),
                page_start=page_number,
                page_end=page_end,
            )
        )
    return sections