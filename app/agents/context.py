"""Context management helpers: conversation history windowing, passage budgets, planner listing cap.

Token counts are a cheap ~4 characters/token estimate, consistent with the chunker. The goal is
bounded, predictable prompts (history turns, retrieved passages, planner document list), not exact
model tokenizer counts.
"""

from __future__ import annotations

import re
from math import ceil


def estimate_tokens(text: str) -> int:
    return max(1, ceil(len(text) / 4)) if text else 0


def truncate_text(text: str, max_chars: int) -> str:
    """Cut text to at most max_chars, appending an ellipsis when shortened."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return text[:max_chars]
    return text[: max_chars - 1].rstrip() + "…"


def normalize_history(history) -> list[dict[str, str]]:
    """Accept dicts {'question', 'answer'} or (question, answer) pairs; drop empty questions."""
    turns: list[dict[str, str]] = []
    for item in history or []:
        if isinstance(item, dict):
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            question, answer = str(item[0]).strip(), str(item[1]).strip()
        else:
            continue
        if question:
            turns.append({"question": question, "answer": answer})
    return turns


def format_history(history: list[dict[str, str]]) -> str:
    lines = []
    for turn in history:
        lines.append(f"User: {turn['question']}")
        lines.append(f"Assistant: {turn['answer']}")
    return "\n".join(lines)


def trim_history(history, max_turns: int, max_tokens: int) -> tuple[list[dict[str, str]], dict]:
    """Keep the newest turns that fit the turn and token budget. Oldest turns are dropped first."""
    turns = normalize_history(history)
    total_turns = len(turns)
    recent = turns[-max_turns:] if max_turns > 0 else []
    kept: list[dict[str, str]] = []
    used = 0
    for turn in reversed(recent):
        cost = estimate_tokens(f"User: {turn['question']}\nAssistant: {turn['answer']}") + 2
        if used + cost <= max_tokens:
            kept.append(turn)
            used += cost
            continue
        if not kept:  # the newest turn alone is too big: truncate its answer to make room
            overhead = estimate_tokens(f"User: {turn['question']}\nAssistant: ") + 2
            room = max_tokens - overhead
            if room > 20:
                answer = truncate_text(turn["answer"], room * 4)
                kept.append({"question": turn["question"], "answer": answer})
                used += estimate_tokens(f"User: {turn['question']}\nAssistant: {answer}") + 2
        break
    kept.reverse()
    info = {
        "history_turns_used": len(kept),
        "history_turns_dropped": total_turns - len(kept),
        "history_tokens": used,
    }
    return kept, info


def _passage_header(passage: dict) -> str:
    start, end = passage["pages"]
    pages = str(start) if start == end else f"{start}-{end}"
    return f"[0] ({passage['document']}, pages {pages}, section: {passage['section'] or 'n/a'})\n"


def fit_passages(passages: list[dict], token_budget: int) -> tuple[list[dict], dict]:
    """Keep the highest-ranked passages that fit the token budget, keeping order.

    Drops from the tail (lowest-ranked passages); if even the first passage does not fit, truncates
    its text instead so the model always sees the top-ranked evidence. Passages are renumbered so
    citations stay contiguous [1..n].
    """
    kept: list[dict] = []
    used = 0
    dropped = 0
    truncated = 0
    for passage in passages:
        header_tokens = estimate_tokens(_passage_header(passage))
        text_tokens = estimate_tokens(passage["text"])
        if used + header_tokens + text_tokens <= token_budget:
            kept.append(dict(passage))
            used += header_tokens + text_tokens
            continue
        if not kept:
            room_tokens = token_budget - header_tokens
            if room_tokens > 20:
                clipped = dict(passage)
                clipped["text"] = truncate_text(passage["text"], room_tokens * 4)
                kept.append(clipped)
                used += header_tokens + estimate_tokens(clipped["text"])
                truncated += 1
            else:
                dropped += 1
            continue
        dropped += 1

    for number, passage in enumerate(kept, 1):
        passage["number"] = number
    info = {
        "passages_kept": len(kept),
        "passages_dropped": dropped,
        "passages_truncated": truncated,
        "passage_tokens": used,
    }
    return kept, info


# Curated aliases for the six demo papers; other documents are matched by file name/title.
_PAPER_PATTERNS = {
    "dpr": re.compile(r"\bdpr\b|dense passage retriev(?:er|al)", re.IGNORECASE),
    "colbert": re.compile(r"\bcolbert\b", re.IGNORECASE),
    "rag": re.compile(r"(?<!self-)\brag\b|retrieval[- ]augmented generation", re.IGNORECASE),
    "beir": re.compile(r"\bbeir\b", re.IGNORECASE),
    "lost_in_middle": re.compile(r"lost[- ]in[- ]the[- ]middle", re.IGNORECASE),
    "self_rag": re.compile(r"\bself[- ]?rag\b", re.IGNORECASE),
}
_DEMO_KEYS = {
    "dpr": "dpr", "colbert": "colbert", "rag": "rag", "beir": "beir",
    "lost_in_middle": "lost_in_middle", "self_rag": "self_rag",
}


def detect_mentioned_documents(question: str, library: list[dict]) -> list[str]:
    """Library documents explicitly mentioned in a question (file name/title or known paper alias)."""
    text = question or ""
    lowered = text.lower()
    mentioned: list[str] = []
    for doc in library:
        name = doc.get("document_name") or ""
        title = doc.get("document_title") or ""
        matched = (name and name.lower() in lowered) or (title and title.lower() in lowered)
        if not matched:
            lowered_name = name.lower()
            for prefix, pattern in _PAPER_PATTERNS.items():
                if _DEMO_KEYS[prefix] in lowered_name and pattern.search(text):
                    matched = True
                    break
        if matched:
            mentioned.append(name)
    return mentioned


def cap_library_listing(library: list[dict], max_docs: int) -> tuple[str, set[str]]:
    """Planner prompt listing capped to max_docs documents; returns (text, listed names)."""
    shown = library[:max_docs] if max_docs > 0 else library
    lines = [
        f"- {doc['document_name']}: {doc.get('document_title') or 'untitled'}"
        for doc in shown
    ]
    if len(library) > len(shown):
        lines.append(f"... and {len(library) - len(shown)} more documents")
    return "\n".join(lines), {doc["document_name"] for doc in shown}
