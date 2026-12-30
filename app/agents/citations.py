"""Citation parsing and a code-only check of whether cited passages support each sentence.

The support check is a lexical proxy: a sentence counts as supported when every number it
states appears in the cited passages and enough of its content words do too. It catches
invented numbers and citations to the wrong passage; it cannot judge paraphrase, so an
LLM judge is used as a second, semantic check in the evaluation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.ingestion.chunker import split_sentences

ABSTAIN_MARKER = "do not contain enough information"
SUPPORT_THRESHOLD = 0.5

_CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[a-z][a-z0-9]{2,}")
_DASHES = dict.fromkeys(map(ord, "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), " ")  # split compound words
_LATEX = re.compile(r"\\\(.*?\\\)|\\\[.*?\\\]|\$[^$]*\$|\\[A-Za-z]+")
_STOP = set(
    "the and for with that this these those are was were been being from which who what how does did not "
    "can could may might also than then their there such into over between each both using use used its "
    "has have had but all any more most other some only very about after before while where when into".split()
)


def extract_citations(text: str) -> list[int]:
    """Every passage number cited in the text, in order of appearance."""
    return [int(n) for match in _CITE.findall(text) for n in re.split(r"[,;]\s*", match.strip())]


def _tokens(text: str) -> set[str]:
    text = _LATEX.sub(" ", _CITE.sub(" ", text.lower())).translate(_DASHES)
    return {t.replace(",", "") if t[0].isdigit() else t for t in _TOKEN.findall(text) if t not in _STOP}


def _sentences(answer: str) -> list[str]:
    merged: list[str] = []
    for sentence in split_sentences(answer):
        if merged and not _tokens(sentence) and _CITE.search(sentence):  # an orphan "[2]." after a period
            merged[-1] += " " + sentence
        else:
            merged.append(sentence)
    return merged


def check_answer(answer: str, passages: Sequence) -> dict:
    """Citation report for one answer. `passages[i]` is cited as [i + 1] and needs a .text."""
    if ABSTAIN_MARKER in answer.lower():
        return {"abstained": True, "claims": 0, "cited_claims": 0, "supported_claims": 0,
                "invalid_citations": [], "citation_coverage": None, "citation_precision": None}

    texts = [_tokens(p.text) for p in passages]
    claims = cited = supported = 0
    invalid: list[int] = []
    for sentence in _sentences(answer):
        tokens = _tokens(sentence)
        if len(tokens) < 2:
            continue  # a heading or filler such as "In summary:"
        claims += 1
        ids = extract_citations(sentence)
        bad = [i for i in ids if not 1 <= i <= len(passages)]
        invalid += bad
        valid = [i for i in ids if 1 <= i <= len(passages)]
        if not valid:
            continue
        cited += 1
        evidence = set().union(*(texts[i - 1] for i in valid))
        numbers = {t for t in tokens if t[0].isdigit()}
        words = tokens - numbers
        overlap = len(words & evidence) / len(words) if words else 1.0
        if numbers <= evidence and overlap >= SUPPORT_THRESHOLD:
            supported += 1
    return {
        "abstained": False, "claims": claims, "cited_claims": cited, "supported_claims": supported,
        "invalid_citations": sorted(set(invalid)),
        "citation_coverage": cited / claims if claims else None,
        "citation_precision": supported / cited if cited else None,
    }