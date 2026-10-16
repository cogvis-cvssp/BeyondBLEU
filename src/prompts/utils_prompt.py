from __future__ import annotations

import ast
from pathlib import Path


def read_prompt(path: Path) -> str:
    """Load prompt text, supporting files stored as per-line Python string literals."""
    raw = path.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if lines and all(ln[0] in {'"', "'"} and ln[-1] == ln[0] for ln in lines):
        try:
            return "".join(ast.literal_eval(ln) for ln in lines)
        except Exception:  # noqa: BLE001
            pass
    return raw.strip()
