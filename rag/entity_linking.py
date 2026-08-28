from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

# ── Entity CSV path ───────────────────────────────────────────────────────────

from config import load_config

ROOT = Path(__file__).parent.parent
ENTITIES_CSV = ROOT / load_config().kg.output_dir / "entities.csv"

# ── Keyword extraction ────────────────────────────────────────────────────────

_ZH_STOP = set("是的了吗呢吧啊哦也都还在和与及或但而且因为所以如果虽然然后那这哪里一年几何什么谁怎为何时地被由从到对于按")

def _extract_keywords(text: str) -> List[str]:
    """Split question into candidate entity keywords (Chinese n-grams + alpha-nums)."""
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", " ", text)
    tokens = re.split(r"\s+", text.strip())
    keywords = []
    for tok in tokens:
        buf: list[str] = []
        for ch in tok:
            if ch in _ZH_STOP:
                if len(buf) >= 2:
                    keywords.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        if len(buf) >= 2:
            keywords.append("".join(buf))
    # Add shorter n-grams for long tokens
    for kw in list(keywords):
        if len(kw) > 6:
            for n in (4, 3, 2):
                for i in range(len(kw) - n + 1):
                    keywords.append(kw[i:i+n])
    return list(dict.fromkeys(keywords))


# ── Embedding-based entity index ──────────────────────────────────────────────

_COLLECTION = "entity_embeddings"
_entity_col = None  # cached ChromaDB collection


def _get_entity_collection(chroma_dir: str, emb_base_url: str, emb_model: str):
    """Build (once) and return the entity embedding collection."""
    global _entity_col
    if _entity_col is not None:
        return _entity_col

    import chromadb
    from langchain_openai import OpenAIEmbeddings
    from tqdm import tqdm

    # Use a dedicated sub-directory so entity index doesn't mix with text chunks
    entity_dir = str(Path(chroma_dir) / "entity_index")
    client = chromadb.PersistentClient(path=entity_dir)
    col = client.get_or_create_collection(_COLLECTION)

    if col.count() == 0:
        # Build index from entities.csv
        with open(ENTITIES_CSV, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        emb = OpenAIEmbeddings(model=emb_model, base_url=emb_base_url, api_key="dummy")
        ids, docs, metas = [], [], []
        for r in rows:
            desc = re.sub(r"[{}\"]", "", r.get("properties") or "")  # simple strip, no json parse needed
            text = f"{r['name']}: {desc}".strip(": ") if desc else r["name"]
            ids.append(r["id"])
            docs.append(text)
            metas.append({"name": r["name"], "type": r.get("type", "")})

        print(f"[EntityIndex] Indexing {len(ids)} entities...")
        for i in tqdm(range(0, len(ids), 64), desc="Embedding"):
            vecs = emb.embed_documents(docs[i:i+64])
            col.add(ids=ids[i:i+64], embeddings=vecs, documents=docs[i:i+64], metadatas=metas[i:i+64])
        print(f"[EntityIndex] Done ({col.count()} indexed).")

    _entity_col = col
    return col


# ── Public API ────────────────────────────────────────────────────────────────

def link_entities(
    graph,
    question: str,
    top_k: int = 5,
    chroma_dir: Optional[str] = None,
    emb_base_url: Optional[str] = None,
    emb_model: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Link question to KG entities via semantic search (with lexical fallback)."""

    # 1. Semantic: embed question → cosine search entity index
    if chroma_dir and emb_base_url and emb_model:
        try:
            from langchain_openai import OpenAIEmbeddings
            col = _get_entity_collection(chroma_dir, emb_base_url, emb_model)
            emb = OpenAIEmbeddings(model=emb_model, base_url=emb_base_url, api_key="dummy")
            hits = col.query(query_embeddings=[emb.embed_query(question)], n_results=top_k)
            results = [
                {"id": eid, "name": m["name"], "type": m.get("type", ""), "description": ""}
                for eid, m in zip(hits["ids"][0], hits["metadatas"][0])
            ]
            if results:
                return results
        except Exception as e:
            print(f"[EntityLinking] Semantic search failed ({e}), falling back to lexical.")

    # 2. Lexical fallback: substring match over graph node names
    keywords = [k.lower() for k in _extract_keywords(question) if len(k) >= 2]
    if not keywords:
        return []
    matches = []
    for nid, data in graph.nodes(data=True):
        name = data.get("name", "")
        nl = name.lower()
        if nl and any(k in nl or nl in k for k in keywords):
            matches.append({"id": nid, "name": name, "type": data.get("type", ""),
                            "description": data.get("description", "")})
    matches.sort(key=lambda m: len(m["name"]), reverse=True)
    return matches[:top_k]
