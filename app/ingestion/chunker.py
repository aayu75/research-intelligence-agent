"""Section-aware chunking with overlap and page tracking.

Rules:
  * chunks never cross a section boundary (so 'methods' text never mixes with 'results');
  * paragraphs are kept whole when possible, split by sentence when too long;
  * a paragraph cut by a page break is stitched back together;
  * consecutive chunks of a section share a short sentence-level overlap;
  * every chunk records page_start/page_end for citations.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from itertools import groupby
from math import ceil

from .cleaning import join_lines
from .models import ParsedDocument
from .sections import canonical_name, heading_level
from .chunk_models import Chunk


@dataclass(frozen=True)
class ChunkerConfig:
    max_tokens: int = 400
    overlap_tokens: int = 60
    min_tokens: int = 80  # a smaller final chunk is merged into the previous one
    exclude_sections: frozenset[str] = frozenset({"references", "acknowledgments"})
    include_front_matter: bool = False  # authors/affiliations before the first heading


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 chars/token). Swap in the embedding model's tokenizer later."""
    return max(1, ceil(len(text) / 4))


# --------------------------------------------------------------------------- sentences

_ABBREV = re.compile(
    r"\b(?:et al|e\.g|i\.e|fig|figs|eq|eqs|sec|tab|vs|cf|approx|dr|prof)\.$", re.IGNORECASE
)


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation, re-joining after common abbreviations."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    merged: list[str] = []
    for part in parts:
        if merged and (part[:1].islower() or _ABBREV.search(merged[-1])):
            merged[-1] += " " + part
        else:
            merged.append(part)
    return [p for p in merged if p]


def _split_words(text: str, max_chars: int) -> list[str]:
    """Last resort for a 'sentence' longer than a whole chunk (garbled equations, tables)."""
    out, current = [], ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > max_chars:
            out.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        out.append(current)
    return out


# --------------------------------------------------------------------------- internals


@dataclass
class _Ctx:
    title: str
    path: list[str]
    canonical: str | None  # effective: inherited from nearest recognised ancestor


@dataclass
class _Unit:  # one paragraph (possibly stitched across a page break)
    uid: int
    text: str
    page_start: int
    page_end: int
    section_idx: int


@dataclass
class _Piece:  # a unit, or a sentence of a long unit
    text: str
    page_start: int
    page_end: int
    unit_id: int


@dataclass
class _Draft:
    pieces: list[_Piece] = field(default_factory=list)
    n_overlap: int = 0
    tokens: int = 0

    @property
    def has_new(self) -> bool:
        return len(self.pieces) > self.n_overlap

    def add(self, piece: _Piece, overlap: bool = False) -> None:
        self.pieces.append(piece)
        self.tokens += estimate_tokens(piece.text)
        if overlap:
            self.n_overlap += 1


_TERMINAL = (".", "?", "!", ":", ";", '"', "\u201d", ")", "]")


def _collect_units(doc: ParsedDocument, cfg: ChunkerConfig) -> tuple[list[_Ctx], list[_Unit]]:
    ctxs: list[_Ctx] = []
    units: list[_Unit] = []
    stack: list[tuple[int, str, str | None]] = []  # (level, title, own canonical)
    current = -1
    excluded = False

    for page in doc.pages:
        for block in page.blocks:
            if block.kind == "title":
                continue
            if block.kind == "heading":
                level = heading_level(block.text)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, block.text, canonical_name(block.text)))
                effective = next((c for _, _, c in reversed(stack) if c), None)
                ctxs.append(_Ctx(block.text, [t for _, t, _ in stack], effective))
                current = len(ctxs) - 1
                excluded = effective in cfg.exclude_sections
                continue
            if excluded:
                continue

            prev = units[-1] if units else None
            if (
                prev is not None
                and prev.section_idx == current
                and prev.page_end + 1 == page.page_number
                and not prev.text.endswith(_TERMINAL)
                and block.text[:1].islower()
            ):  # paragraph continues across a page break
                prev.text = join_lines([prev.text, block.text])
                prev.page_end = page.page_number
            else:
                units.append(_Unit(len(units), block.text, page.page_number, page.page_number, current))

    if ctxs and not cfg.include_front_matter:
        units = [u for u in units if u.section_idx != -1]
    return ctxs, units


def _to_pieces(unit: _Unit, cfg: ChunkerConfig) -> list[_Piece]:
    if estimate_tokens(unit.text) <= cfg.max_tokens:
        return [_Piece(unit.text, unit.page_start, unit.page_end, unit.uid)]
    pieces = []
    for sentence in split_sentences(unit.text):
        if estimate_tokens(sentence) <= cfg.max_tokens:
            parts = [sentence]
        else:
            parts = _split_words(sentence, cfg.max_tokens * 4)
        pieces += [_Piece(p, unit.page_start, unit.page_end, unit.uid) for p in parts]
    return pieces


def _overlap_pieces(draft: _Draft, cfg: ChunkerConfig) -> list[_Piece]:
    if cfg.overlap_tokens <= 0:
        return []
    remaining, out = cfg.overlap_tokens, []
    for piece in reversed(draft.pieces):
        tokens = estimate_tokens(piece.text)
        if tokens <= remaining:
            out.append(piece)
            remaining -= tokens
            continue
        taken = []
        for sentence in reversed(split_sentences(piece.text)):
            cost = estimate_tokens(sentence)
            if cost > remaining:
                break
            taken.append(sentence)
            remaining -= cost
        if taken:
            text = " ".join(reversed(taken))
            out.append(_Piece(text, piece.page_start, piece.page_end, piece.unit_id))
        break
    return list(reversed(out))


def _pack(pieces: list[_Piece], cfg: ChunkerConfig) -> list[_Draft]:
    drafts: list[_Draft] = []
    cur = _Draft()
    for piece in pieces:
        cost = estimate_tokens(piece.text)
        if cur.has_new and cur.tokens + cost > cfg.max_tokens:
            drafts.append(cur)
            cur = _Draft()
            for overlap in _overlap_pieces(drafts[-1], cfg):
                cur.add(overlap, overlap=True)
            if cur.tokens + cost > cfg.max_tokens:  # no room for overlap
                cur = _Draft()
        cur.add(piece)
    if cur.has_new:
        drafts.append(cur)
    return drafts


def _merge_small_tail(drafts: list[_Draft], cfg: ChunkerConfig) -> list[_Draft]:
    if len(drafts) < 2:
        return drafts
    last, prev = drafts[-1], drafts[-2]
    new_pieces = last.pieces[last.n_overlap:]
    new_tokens = sum(estimate_tokens(p.text) for p in new_pieces)
    if new_tokens < cfg.min_tokens and prev.tokens + new_tokens <= cfg.max_tokens * 1.25:
        for p in new_pieces:
            prev.add(p)
        drafts.pop()
    return drafts


def _render(pieces: list[_Piece]) -> str:
    out, prev = "", None
    for piece in pieces:
        if prev is None:
            out = piece.text
        else:
            out += (" " if piece.unit_id == prev.unit_id else "\n\n") + piece.text
        prev = piece
    return out


# --------------------------------------------------------------------------- public API


def chunk_document(doc: ParsedDocument, config: ChunkerConfig | None = None) -> list[Chunk]:
    """Split a parsed document into section-bounded, page-cited chunks."""
    cfg = config or ChunkerConfig()
    ctxs, units = _collect_units(doc, cfg)
    title = doc.detected_title or doc.metadata.title
    chunks: list[Chunk] = []

    for section_idx, group in groupby(units, key=lambda u: u.section_idx):
        pieces = [p for unit in group for p in _to_pieces(unit, cfg)]
        drafts = _merge_small_tail(_pack(pieces, cfg), cfg)
        ctx = ctxs[section_idx] if section_idx >= 0 else None

        for draft in drafts:
            text = _render(draft.pieces)
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.document_id[:12]}-{index:04d}",
                    chunk_index=index,
                    document_id=doc.document_id,
                    document_name=doc.document_name,
                    document_title=title,
                    text=text,
                    page_start=min(p.page_start for p in draft.pieces),
                    page_end=max(p.page_end for p in draft.pieces),
                    section=ctx.title if ctx else None,
                    section_path=list(ctx.path) if ctx else [],
                    section_canonical=ctx.canonical if ctx else None,
                    token_estimate=estimate_tokens(text),
                    char_count=len(text),
                    content_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
                )
            )
    return chunks