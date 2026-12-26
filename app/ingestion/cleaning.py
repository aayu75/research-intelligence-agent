"""Text cleaning helpers for research-paper PDFs."""

from __future__ import annotations

import re
import unicodedata

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)
_WHITESPACE = re.compile(r"[ \t\r\f\v\u00a0]+")
_DIGITS = re.compile(r"\d+")

# A bare page number, optionally written "Page 3" or "- 3 -".
PAGE_NUMBER_RE = re.compile(r"[-\u2013\s]*(?:page\s+)?\d{1,4}[-\u2013\s]*", re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Fix ligatures, soft hyphens, zero-width characters and odd whitespace.

    Uses NFC (not NFKC) on purpose: NFKC would flatten math such as x² to x2.
    A soft hyphen at the end of a line is kept as '-' so that join_lines()
    can de-hyphenate it.
    """
    text = text.rstrip()
    if text.endswith("\u00ad"):
        text = text[:-1] + "-"
    text = text.replace("\u00ad", "")
    text = unicodedata.normalize("NFC", text)
    for ligature, plain in _LIGATURES.items():
        text = text.replace(ligature, plain)
    text = text.translate(_ZERO_WIDTH)
    return _WHITESPACE.sub(" ", text).strip()


def join_lines(lines: list[str]) -> str:
    """Join the lines of one paragraph, repairing words split by a hyphen.

    'retrie-' + 'val' becomes 'retrieval'. Heuristic: a line ending in letter+hyphen
    followed by a lowercase-initial line is treated as a split word. Genuine compounds
    broken at a line end (e.g. 'state-of-' + 'the-art') are mis-joined; this is rare
    and accepted.
    """
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-") and len(out) >= 2 and out[-2].isalpha() and line[0].islower():
            out = out[:-1] + line
        else:
            out += " " + line
    return out


def margin_key(text: str) -> str:
    """Normalise a header/footer so 'Page 3' and 'Page 4' share one key."""
    return _DIGITS.sub("#", _WHITESPACE.sub(" ", text.lower())).strip()


def is_page_number(text: str) -> bool:
    return bool(PAGE_NUMBER_RE.fullmatch(text.strip()))