"""Load a .env file from the project root into os.environ.

Variables that are already set in the real environment win, so a value typed in the terminal
still overrides the file. Empty values (a placeholder such as `GROQ_API_KEY=`) are skipped.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def load_dotenv(path: Path = ENV_PATH) -> dict[str, str]:
    """Read KEY=value lines; returns the variables that were set from the file."""
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw in path.read_text(encoding="utf-8-sig").splitlines():  # utf-8-sig: Windows may add a BOM
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded