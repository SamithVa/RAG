"""Human-feedback store (subsystem 3 — human-in-the-loop).

Records 👍/👎 (and optional notes) on individual answers as JSON-lines, and
summarizes them. Used by the interactive CLI to collect runtime preference data
and to report how much human feedback has been gathered.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Union

_Path = Union[str, Path]


def record_feedback(path: _Path, entry: Dict) -> None:
    """Append one feedback record (a dict) as a JSON line, creating the file if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_feedback(path: _Path) -> List[Dict]:
    """Read all feedback records; returns [] if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    rows: List[Dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def summarize_feedback(path: _Path) -> Dict:
    """Aggregate feedback into counts and an up-vote rate."""
    rows = load_feedback(path)
    up = sum(1 for r in rows if r.get("vote") == "up")
    down = sum(1 for r in rows if r.get("vote") == "down")
    total = len(rows)
    return {
        "total": total,
        "up": up,
        "down": down,
        "up_rate": round(up / total, 3) if total else 0.0,
    }
