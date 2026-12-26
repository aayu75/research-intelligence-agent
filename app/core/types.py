"""Small shared types with no dependencies (avoids circular imports)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SearchMode = Literal["hybrid", "dense", "sparse"]


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]