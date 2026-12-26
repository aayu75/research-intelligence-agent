"""PDF ingestion: validate, hash, extract page-level text, clean, detect structure."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import ceil
from pathlib import Path

import pymupdf

from .cleaning import is_page_number, join_lines, margin_key, normalize_text
from .models import (
    DocumentMetadata,
    ExtractionStats,
    PageContent,
    ParsedDocument,
    TextBlock,
)
from .sections import finalize_structure, looks_like_heading

logger = logging.getLogger(__name__)

MIN_CHARS_FOR_TEXT_PAGE = 25  # below this, a page with images is treated as a scan
LOW_COVERAGE_WARNING = 0.5


class PDFIngestionError(Exception):
    """Base class for ingestion failures."""


class InvalidPDFError(PDFIngestionError):
    """The file is not a readable PDF."""


class EncryptedPDFError(PDFIngestionError):
    """The PDF is encrypted and the supplied password did not work."""


# --------------------------------------------------------------------------- helpers


def calculate_file_hash(file_path: Path) -> str:
    """SHA-256 of the file contents, read in 1 MB chunks."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


_PDF_DATE = re.compile(
    r"^D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(?:([Zz+\-])(\d{2})?'?(\d{2})?'?)?"
)


def parse_pdf_date(raw: str | None) -> datetime | None:
    """Convert a PDF date string such as "D:20240115103000+05'30'" to a datetime."""
    if not raw:
        return None
    match = _PDF_DATE.match(raw.strip())
    if not match:
        return None
    year, month, day, hour, minute, second, sign, off_h, off_m = match.groups()
    try:
        parsed = datetime(
            int(year), int(month or 1), int(day or 1),
            int(hour or 0), int(minute or 0), int(second or 0),
        )
    except ValueError:
        return None
    if sign in ("+", "-"):
        offset = timedelta(hours=int(off_h or 0), minutes=int(off_m or 0))
        parsed = parsed.replace(tzinfo=timezone(-offset if sign == "-" else offset))
    elif sign in ("Z", "z"):
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or "bold" in span["font"].lower()


@dataclass
class _RawBlock:
    text: str
    bbox: tuple[float, float, float, float]
    font_size: float
    is_bold: bool
    n_lines: int
    in_margin: bool


def _validate(path: Path, max_size_mb: float) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise InvalidPDFError("The provided path is not a file.")
    if path.suffix.lower() != ".pdf":
        raise InvalidPDFError("Only PDF files are supported.")
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb == 0:
        raise InvalidPDFError("The file is empty.")
    if size_mb > max_size_mb:
        raise InvalidPDFError(f"File is {size_mb:.1f} MB, above the {max_size_mb} MB limit.")
    with path.open("rb") as file:
        if b"%PDF" not in file.read(1024):  # the header may follow a few junk bytes
            raise InvalidPDFError("File does not look like a PDF (missing %PDF header).")


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    bbox: tuple[float, float, float, float]
    sizes: Counter
    bold_chars: int
    total_chars: int


_STYLE_SIZE_DELTA = 0.8  # a font size jump of this many points starts a new block


def _read_line(line: dict, size_counter: Counter) -> _Line | None:
    """Text and style of one line; None if it is empty or rotated (arXiv stamp, axis labels)."""
    if abs(line["dir"][1]) > 0.3:
        return None
    parts: list[str] = []
    sizes: Counter = Counter()
    bold_chars = total_chars = 0
    for span in line["spans"]:
        parts.append(span["text"])
        n_chars = len(span["text"].strip())
        if n_chars:
            size = round(span["size"] * 2) / 2
            sizes[size] += n_chars
            size_counter[size] += n_chars
            total_chars += n_chars
            bold_chars += n_chars if _is_bold(span) else 0
    text = normalize_text("".join(parts))
    if not text or not sizes:
        return None
    return _Line(
        text=text,
        size=sizes.most_common(1)[0][0],
        bold=bold_chars / total_chars >= 0.9,
        bbox=tuple(line["bbox"]),
        sizes=sizes,
        bold_chars=bold_chars,
        total_chars=total_chars,
    )


def _same_style(a: _Line, b: _Line) -> bool:
    return a.bold == b.bold and abs(a.size - b.size) < _STYLE_SIZE_DELTA


def _same_row(a: _Line, b: _Line) -> bool:
    """Two lines on the same visual row, e.g. a section number and its title."""
    shorter = min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1])
    if shorter <= 0:
        return False
    return (min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])) / shorter >= 0.6


def _visual_line_count(segment: list[_Line]) -> int:
    """Number of text rows. A section number drawn apart from its title shares a row with it,
    so '3' + two wrapped title lines count as 2 rows, not 3. A row of 3+ pieces is a table
    row, and then the raw line count is kept so that it is never mistaken for a heading."""
    rows = [1]
    for prev, line in zip(segment, segment[1:]):
        if _same_row(prev, line):
            rows[-1] += 1
        else:
            rows.append(1)
    return len(rows) if max(rows) <= 2 else len(segment)


def _extract_page(
    page: pymupdf.Page, sort_blocks: bool, margin_ratio: float, size_counter: Counter
) -> tuple[list[_RawBlock], int]:
    """Return the text blocks of a page, plus its image count.

    PyMuPDF often puts a heading and the paragraph right below it into ONE block, so a
    block is split wherever the line style changes (bold <-> regular, or a font size jump).
    """
    data = page.get_text("dict", sort=sort_blocks)
    height = page.rect.height
    blocks: list[_RawBlock] = []
    images = 0

    for raw in data["blocks"]:
        if raw["type"] == 1:
            images += 1
            continue

        segments: list[list[_Line]] = []
        for raw_line in raw["lines"]:
            line = _read_line(raw_line, size_counter)
            if line is None:
                continue
            if segments and (_same_style(segments[-1][-1], line) or _same_row(segments[-1][-1], line)):
                segments[-1].append(line)
            else:
                segments.append([line])

        for segment in segments:
            text = join_lines([ln.text for ln in segment])
            if not text:
                continue
            sizes: Counter = Counter()
            for ln in segment:
                sizes.update(ln.sizes)
            total = sum(ln.total_chars for ln in segment)
            bold = sum(ln.bold_chars for ln in segment)
            x0 = min(ln.bbox[0] for ln in segment)
            y0 = min(ln.bbox[1] for ln in segment)
            x1 = max(ln.bbox[2] for ln in segment)
            y1 = max(ln.bbox[3] for ln in segment)
            blocks.append(
                _RawBlock(
                    text=text,
                    bbox=(x0, y0, x1, y1),
                    font_size=sizes.most_common(1)[0][0],
                    is_bold=total > 0 and bold / total >= 0.9,
                    n_lines=_visual_line_count(segment),
                    in_margin=y1 <= height * margin_ratio or y0 >= height * (1 - margin_ratio),
                )
            )
    return blocks, images


def _strip_margins(pages: list[list[_RawBlock]]) -> int:
    """Remove running headers/footers and bare page numbers. Returns blocks removed."""
    pages_per_key: Counter = Counter()
    for blocks in pages:
        pages_per_key.update({margin_key(b.text) for b in blocks if b.in_margin})

    threshold = max(3, ceil(0.4 * len(pages)))
    repeated = {key for key, count in pages_per_key.items() if count >= threshold}

    removed = 0
    for blocks in pages:
        kept = [
            b for b in blocks
            if not (b.in_margin and (margin_key(b.text) in repeated or is_page_number(b.text)))
        ]
        removed += len(blocks) - len(kept)
        blocks[:] = kept
    return removed


# --------------------------------------------------------------------------- public API


def parse_pdf(
    file_path: str | Path,
    *,
    password: str = "",
    max_size_mb: float = 100.0,
    margin_ratio: float = 0.08,
    sort_blocks: bool = False,
) -> ParsedDocument:
    """Extract page-level text, metadata and structure from a PDF.

    Args:
        password: tried if the PDF is encrypted (an empty password is always tried).
        margin_ratio: top/bottom fraction of the page searched for headers/footers.
        sort_blocks: sort blocks top-to-bottom. Leave False for two-column papers;
            sorting interleaves the columns. The PDF's own order is usually correct
            for LaTeX output.
    """
    start = time.perf_counter()
    path = Path(file_path)
    _validate(path, max_size_mb)
    document_id = calculate_file_hash(path)
    warnings: list[str] = []

    try:
        pdf = pymupdf.open(path)
    except Exception as exc:  # pymupdf raises several exception types here
        raise InvalidPDFError(f"Could not open PDF: {exc}") from exc

    with pdf:
        if pdf.needs_pass and not pdf.authenticate(password):
            raise EncryptedPDFError("PDF is encrypted and the password is missing or wrong.")

        meta = pdf.metadata or {}
        try:  # the PDF's own bookmarks: [level, title, page]; most LaTeX papers have them
            toc = [(title, page) for _level, title, page in pdf.get_toc()]
        except Exception:  # a damaged outline must never break ingestion
            toc = []
        total_pages = len(pdf)
        if total_pages == 0:
            raise InvalidPDFError("The PDF has no pages.")

        size_counter: Counter = Counter()
        raw_pages: list[list[_RawBlock]] = []
        image_counts: list[int] = []
        for page in pdf:
            blocks, images = _extract_page(page, sort_blocks, margin_ratio, size_counter)
            raw_pages.append(blocks)
            image_counts.append(images)

    margin_removed = _strip_margins(raw_pages)
    body_size = size_counter.most_common(1)[0][0] if size_counter else 10.0

    # Build typed blocks and detect headings.
    typed_pages: list[tuple[int, list[TextBlock]]] = []
    for page_number, raw_blocks in enumerate(raw_pages, start=1):
        typed_pages.append(
            (
                page_number,
                [
                    TextBlock(
                        text=b.text,
                        kind="heading"
                        if looks_like_heading(b.text, b.n_lines, b.font_size, b.is_bold, body_size)
                        else "body",
                        bbox=b.bbox,
                        font_size=b.font_size,
                        is_bold=b.is_bold,
                    )
                    for b in raw_blocks
                ],
            )
        )
    sections, detected_title = finalize_structure(typed_pages, body_size, toc)

    pages: list[PageContent] = []
    for (page_number, blocks), images in zip(typed_pages, image_counts):
        text = "\n\n".join(b.text for b in blocks)
        chars = len(text)
        pages.append(
            PageContent(
                page_number=page_number,
                text=text,
                blocks=blocks,
                character_count=chars,
                word_count=len(text.split()),
                image_count=images,
                is_empty=chars == 0,
                needs_ocr=chars < MIN_CHARS_FOR_TEXT_PAGE and images > 0,
            )
        )

    pages_with_text = sum(not p.is_empty for p in pages)
    stats = ExtractionStats(
        pages_with_text=pages_with_text,
        empty_pages=total_pages - pages_with_text,
        pages_needing_ocr=sum(p.needs_ocr for p in pages),
        extraction_coverage=pages_with_text / total_pages,
        total_characters=sum(p.character_count for p in pages),
        total_words=sum(p.word_count for p in pages),
        margin_blocks_removed=margin_removed,
        section_count=len(sections),
    )

    if stats.extraction_coverage < LOW_COVERAGE_WARNING:
        warnings.append(
            f"Only {stats.extraction_coverage:.0%} of pages contain text; this looks like a scan."
        )
    if stats.pages_needing_ocr:
        warnings.append(f"{stats.pages_needing_ocr} page(s) need OCR.")
    if not sections and stats.total_words > 0:
        warnings.append("No section headings detected; chunking will fall back to paragraphs.")

    elapsed = time.perf_counter() - start
    logger.info(
        "Parsed %s: %d pages, %d sections, %d margin blocks removed, %.2fs",
        path.name, total_pages, len(sections), margin_removed, elapsed,
    )

    return ParsedDocument(
        document_id=document_id,
        document_name=path.name,
        metadata=DocumentMetadata(
            title=meta.get("title") or None,
            author=meta.get("author") or None,
            subject=meta.get("subject") or None,
            keywords=meta.get("keywords") or None,
            creation_date=parse_pdf_date(meta.get("creationDate")),
        ),
        detected_title=detected_title,
        total_pages=total_pages,
        pages=pages,
        sections=sections,
        statistics=stats,
        warnings=warnings,
        processing_time_seconds=elapsed,
    )