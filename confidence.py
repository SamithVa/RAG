"""Answer confidence scoring (subsystem 3 — runtime trustworthiness).

A lightweight *epistemic* confidence in [0, 1] attached to every answer at
runtime, derived from how well the retrieved evidence grounds the answer:

  - The model abstaining ("I cannot answer") → 0.0 (no supported answer).
  - Otherwise the mean of the top retrieval/rerank relevance scores — strong,
    consistent retrieval evidence ⇒ higher confidence.
  - With no scores available, a weak prior based on whether any evidence existed.

This is deliberately simple (no model fine-tuning); it satisfies the project's
requirement that each answer carry a confidence score and gives the human-feedback
loop something to calibrate against.
"""
from __future__ import annotations

from typing import List, Optional

# Phrases that signal the model declined to answer (English + Chinese).
_ABSTAIN_MARKERS = (
    "i cannot answer", "cannot answer", "i don't know", "i do not know",
    "无法回答", "不能回答", "无法确定", "没有相关信息", "无法从",
)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def is_abstention(answer: str) -> bool:
    """True if the answer is a refusal / 'cannot answer'."""
    a = (answer or "").strip().lower()
    return any(m in a for m in _ABSTAIN_MARKERS)


def answer_confidence(
    retrieval_scores: Optional[List[float]],
    answer: str,
    *,
    evidence_count: int = 0,
) -> float:
    """Confidence in [0, 1] that `answer` is grounded in the retrieved evidence."""
    if is_abstention(answer):
        return 0.0
    scores = [_clamp01(s) for s in (retrieval_scores or []) if s is not None]
    if scores:
        top = sorted(scores, reverse=True)[:3]
        return round(sum(top) / len(top), 3)
    # No relevance scores: weak prior — some evidence beats none.
    return 0.5 if evidence_count > 0 else 0.2


def confidence_label(score: float) -> str:
    """Bucket a confidence score into a human label (高/中/低)."""
    if score >= 0.66:
        return "高"
    if score >= 0.33:
        return "中"
    return "低"
