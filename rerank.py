"""Re-score vector-retrieved candidates with the SGLang reranker.

Config-gated (config.yaml `rerank`). Any failure falls back to vector order, so
the reranker can never crash a retrieval/eval run.
"""
from __future__ import annotations

import json
import urllib.request

from config import load_config


def _request_scores(cfg, query: str, documents: list[str]) -> list[float]:
    """POST to the SGLang reranker; return one relevance score per document."""
    payload = {"model": cfg.model, "query": query, "documents": documents}
    req = urllib.request.Request(
        cfg.url.rstrip("/") + "/rerank",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)

    results = data["results"] if isinstance(data, dict) else data
    scores = [0.0] * len(documents)
    for r in results:
        scores[r["index"]] = float(r.get("relevance_score", r.get("score", 0.0)))
    return scores


def _order_by_scores(documents: list[str], scores: list[float], top_k: int):
    """Sort documents (and their scores) by score descending, keep top_k."""
    order = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [documents[i] for i in order], [scores[i] for i in order]


def rerank(query: str, documents: list[str], top_k: int) -> list[str]:
    """Return the best `top_k` documents, re-ordered by reranker score.

    Pass-through (documents[:top_k]) when disabled, empty, or on any error.
    """
    docs, _ = rerank_with_scores(query, documents, top_k)
    return docs


def rerank_with_scores(query: str, documents: list[str], top_k: int):
    """Like `rerank`, but also return the per-document relevance scores.

    The scores feed runtime confidence estimation. Returns ``(documents[:top_k], [])``
    — no scores — when reranking is disabled, empty, or on any error.
    """
    cfg = load_config().rerank
    if not cfg.enabled or not documents:
        return documents[:top_k], []
    try:
        scores = _request_scores(cfg, query, documents)
        return _order_by_scores(documents, scores, top_k)
    except Exception as e:
        print(f"[rerank] falling back to vector order ({e})")
        return documents[:top_k], []
