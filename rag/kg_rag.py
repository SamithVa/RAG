"""
Task 2 — KG+RAG Fusion Module
==============================
Integrates Neo4j KG retrieval with ChromaDB text retrieval, then calls an LLM.

Requirements:
  1. Start vLLM server with both models:
       vllm serve Qwen/Qwen3.5-9B Qwen/Qwen3-Embedding-0.6B --dtype bfloat16
  2. Set VLLM_BASE_URL in .env (default: http://localhost:8000/v1)

Fusion strategies (configurable via FUSION_STRATEGY env):
  - weighted_fusion  : KG + text with labeled weight prefixes
  - sequential_fuse  : KG subgraph first, text fills gaps
  - interleaved_fuse : alternate KG and text lines
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import networkx as nx

from config import load_config
from rerank import rerank_with_scores
from confidence import answer_confidence
from kg import graph_store
from rag.entity_linking import link_entities


# ── KG subgraph (formerly rag/subgraph.py) ────────────────────────────────────

def get_subgraph(graph: nx.MultiDiGraph, entity_ids: List[str],
                 depth: int = 1, limit: int = 50) -> Tuple[List[Dict], List[Dict]]:
    """Nodes within `depth` hops (undirected) of any seed entity, plus edges among them.

    Returns (nodes, rels) shaped for the fusion formatter:
      node = {id, name, type}
      rel  = {source_id, target_id, src_name, tgt_name, type, properties:{description}}
    """
    seeds = [e for e in entity_ids if graph.has_node(e)]
    keep, frontier = set(seeds), set(seeds)
    for _ in range(max(1, int(depth))):
        nxt: set = set()
        for n in frontier:
            nxt.update(graph.successors(n))
            nxt.update(graph.predecessors(n))
        keep |= nxt
        frontier = nxt
    keep = set(list(keep)[:limit])

    nodes = [
        {"id": n, "name": graph.nodes[n].get("name", n), "type": graph.nodes[n].get("type", "")}
        for n in keep
    ]
    rels = []
    for u, v, data in graph.edges(keep, data=True):
        if u == v or u not in keep or v not in keep:
            continue
        rels.append({
            "source_id": u, "target_id": v,
            "src_name": graph.nodes[u].get("name", u),
            "tgt_name": graph.nodes[v].get("name", v),
            "type": data.get("type", "RELATES_TO"),
            "properties": {"description": data.get("description", "")},
        })
    return nodes, rels[:limit]


# ── vLLM LLM ────────────────────────────────────────────────────────────────

def _build_llm(base_url: str, model: str, streaming: bool = False):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key="dummy",
        streaming=streaming,
        temperature=0,
        max_tokens=256,
        timeout=60,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )


# ── vLLM Embeddings ────────────────────────────────────────────────────────

def _build_text_retriever(chroma_dir: str, base_url: str, model: str, collection: str, top_n: int):
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings
    emb = OpenAIEmbeddings(
        model=model,
        base_url=base_url,
        api_key="dummy",
    )
    return Chroma(
        persist_directory=chroma_dir,
        collection_name=collection,
        embedding_function=emb,
    ).as_retriever(
        search_kwargs={"k": top_n}
    )


# ── Fusion helpers ─────────────────────────────────────────────────────────

def _format_kg(nodes: List[Dict], rels: List[Dict]) -> List[str]:
    node_map = {n["id"]: n.get("name", n["id"]) for n in nodes}
    lines = []
    for rel in rels:
        src = rel.get("src_name") or node_map.get(rel.get("source_id"), "?")
        tgt = rel.get("tgt_name") or node_map.get(rel.get("target_id"), "?")
        rtype = rel.get("type", "RELATES_TO")
        desc = rel.get("properties", {}).get("description", "")
        lines.append(f"  {src} —[{rtype}]→ {tgt}" + (f": {desc}" if desc else ""))
    return lines


def _format_entity_summaries(linked: List[Dict]) -> str:
    """Format linked entity descriptions as a short summary block."""
    lines = []
    for e in linked:
        desc = e.get("description", "").strip()
        if desc:
            lines.append(f"  {e['name']} ({e.get('type','')}): {desc}")
    if not lines:
        return ""
    return "《实体摘要》\n" + "\n".join(lines)


# English stop words added to the CJK stop set so fillers ("the", "what", "how")
# don't match every line and defeat the relevance filter on English questions.
_RANK_STOP_EN = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'of', 'in', 'on', 'at',
    'to', 'for', 'and', 'or', 'with', 'by', 'as', 'what', 'which', 'who', 'whom',
    'how', 'many', 'much', 'does', 'do', 'did', 'this', 'that', 'these', 'those',
    'our', 'we', 'it', 'its', 'from', 'has', 'have', 'show', 'shown',
}


def _rank_kg_lines(lines: List[str], question: str, top_k: int = 10) -> List[str]:
    """Rank KG evidence lines by question-keyword overlap; drop zero-overlap lines.

    Padding the context with irrelevant triples is what nudges the LLM to fabricate
    instead of abstaining, so lines with no overlap are dropped rather than kept as
    filler to reach top_k.
    """
    import re
    # include single-char CJK, numbers (catches years like 1911), and ASCII words
    q_tokens = set(re.findall(r'[\u4e00-\u9fff]+|[0-9]+|[A-Za-z]+', question))
    # exclude stop words that match almost every line
    stop = {'的', '是', '在', '了', '和', '与', '或', '年', '个', '哪', '那', '什么', '怎么'}
    stop = stop | _RANK_STOP_EN
    q_tokens = {t for t in q_tokens if t and t not in stop and t.lower() not in stop}

    def score(line: str) -> int:
        # score on full line content so description text is considered
        return sum(1 for t in q_tokens if t in line)

    scored = [(score(l), l) for l in lines]
    matches = [l for s, l in sorted(scored, key=lambda x: x[0], reverse=True) if s > 0]
    return matches[:top_k]


def fuse_weighted(kg: List[str], txt: List[str], w: float) -> str:
    kg_part = "\n".join(kg) if kg else "(无知识图谱检索结果)"
    txt_part = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(txt)) if txt else "(无文本检索结果)"
    return (
        f"【知识图谱检索结果】(权重 {w:.0%})\n{kg_part}\n\n"
        f"【文本检索结果】(权重 {1-w:.0%})\n{txt_part}"
    )


def fuse_sequential(kg: List[str], txt: List[str], _: float) -> str:
    parts = ["【知识图谱检索结果】", *(kg or ["  (无结果)"]), "\n【文本检索结果】"]
    if txt:
        parts.extend(f"[{i+1}] {c}" for i, c in enumerate(txt))
    else:
        parts.append("  (无结果)")
    return "\n".join(parts)


def fuse_interleaved(kg: List[str], txt: List[str], _: float) -> str:
    parts = ["【知识图谱 + 文本 交错检索结果】"]
    for i in range(max(len(kg), len(txt))):
        if i < len(kg):
            parts.append(f"  [KG] {kg[i]}")
        if i < len(txt):
            entry = txt[i] if isinstance(txt[i], str) else txt[i][1]
            parts.append(f"  [文本] {entry}")
    return "\n".join(parts)


# ── Prompt ─────────────────────────────────────────────────────────────────

SYSTEM = (
    "You answer questions using ONLY the provided reference material. Do not use "
    "prior knowledge and do not guess. If the material does not clearly contain the "
    "answer, reply exactly: I cannot answer. A specific but unsupported answer is "
    "worse than abstaining. Prefer the knowledge-graph triples, then the text. "
    "Be concise; do not show your reasoning."
)

USER = "Question:\n{question}\n\nReference material:\n{context}\n\nAnswer:"


# ── Answer generation ────────────────────────────────────────────────────────

def _generate(base_url: str, model: str, question: str, context: str, streaming: bool):
    llm = _build_llm(base_url, model, streaming=streaming)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": USER.format(question=question, context=context)},
    ]
    if streaming:
        parts = []
        for chunk in llm.stream(messages):
            c = getattr(chunk, "content", "") or ""
            print(c, end="", flush=True)
            parts.append(c)
        print()
        return "".join(parts), ""
    return llm.invoke(messages).content, ""


# ── Result dataclass ───────────────────────────────────────────────────────

@dataclass
class KGRAGResult:
    question: str
    answer: str
    kg_evidence: List[str]
    text_chunks: List[str]
    linked_entities: List[Dict]
    subgraph_nodes: List[Dict]
    subgraph_rels: List[Dict]
    latency_ms: float
    fusion_strategy: str
    confidence: float = 0.0


# ── Pipeline ───────────────────────────────────────────────────────────────

class KGRAGPipeline:
    def __init__(
        self,
        chroma_dir: str | None = None,
        fusion: str = "weighted_fusion",
        kg_weight: float = 0.5,
        kg_top_k: int = 5,
        text_top_k: int = 5,
        depth: int = 1,
        verbose: bool = False,
    ):
        self.cfg = load_config()
        chroma_dir = chroma_dir or self.cfg.vectordb.chroma_dir
        self.fusion = fusion
        self.kg_weight = kg_weight
        self.kg_top_k = kg_top_k
        self.text_top_k = text_top_k
        self.depth = depth
        self.verbose = verbose
        # Resolve chroma_dir: absolute path wins, relative is anchored to project root
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._chroma_dir = chroma_dir if os.path.isabs(chroma_dir) else os.path.join(root, chroma_dir)
        self._graph = None
        self._retriever = None
        self._warm_entity_index()

    def _warm_entity_index(self):
        """Pre-build entity embedding index at startup (avoids blocking on Q1)."""
        from rag.entity_linking import _get_entity_collection
        try:
            _get_entity_collection(
                self._chroma_dir,
                self.cfg.embedding.url,
                self.cfg.embedding.model,
            )
        except Exception as e:
            print(f"[KGRAGPipeline] Entity index warm-up failed: {e}")

    @property
    def graph(self):
        if self._graph is None:
            self._graph = graph_store.load(self.cfg)
        return self._graph

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = _build_text_retriever(
                chroma_dir=self._chroma_dir,
                base_url=self.cfg.embedding.url,
                model=self.cfg.embedding.model,
                collection=self.cfg.vectordb.collection,
                top_n=self.cfg.rerank.top_n,
            )
        return self._retriever

    def close(self):
        self._graph = None  # in-memory graph; nothing to close

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _kg_retrieve(self, q: str):
        self._log(f"[KG] 知识图谱: {graph_store.graphml_path(self.cfg)}")
        linked = link_entities(
            self.graph, q, top_k=self.kg_top_k,
            chroma_dir=self._chroma_dir,
            emb_base_url=self.cfg.embedding.url,
            emb_model=self.cfg.embedding.model,
        )
        self._log(f"[KG] ✓ 链接实体 ({len(linked)}): {[e['name'] for e in linked]}")
        ids = [e["id"] for e in linked]
        nodes, rels = get_subgraph(
            self.graph, ids, depth=self.depth, limit=20,
        ) if ids else ([], [])

        # Also do keyword search directly on relation descriptions — this finds
        # facts like "1911年 -> 清华学堂" that are unreachable via subgraph traversal
        # from the linked entities.
        kw_rels = self._keyword_rel_search(q, limit=10)
        # Merge: keyword rels take priority (they're ranked by description match),
        # then add remaining subgraph rels not already covered.
        # Build combined list: keyword rels first, then subgraph rels not duplicating them
        kw_keys = {(r["source_id"], r["target_id"], r["type"]) for r in kw_rels}
        subgraph_unique = [r for r in rels if (r["source_id"], r["target_id"], r["type"]) not in kw_keys]
        rels = kw_rels + subgraph_unique
        # Ensure all referenced nodes are in node_map
        existing_ids = {n["id"] for n in nodes}
        for r in kw_rels:
            for nid, nname in [(r["source_id"], r.get("src_name", "")), (r["target_id"], r.get("tgt_name", ""))]:
                if nid and nid not in existing_ids:
                    nodes.append({"id": nid, "name": nname or nid, "type": ""})
                    existing_ids.add(nid)

        self._log(f"[KG] ✓ 子图+关键词: {len(nodes)} 节点, {len(rels)} 边")
        return nodes, rels, linked

    def _keyword_rel_search(self, question: str, limit: int = 20) -> List[Dict]:
        """Search relations whose description contains question keywords, ranked by description coverage."""
        import re
        from rag.entity_linking import _extract_keywords
        # Use both extracted keywords AND individual CJK/digit-strings from question
        extracted = [k for k in _extract_keywords(question) if 2 <= len(k) <= 8]
        cjk_tokens = re.findall(r'[\u4e00-\u9fff]{2,8}|[0-9]{4,}', question)
        keywords = list(dict.fromkeys(extracted + cjk_tokens))  # deduplicated, order-preserving
        stop = {'哪一年', '哪个', '年代', '时候', '什么', '怎么', '为什么', '如何', '请问', '介绍', '哪些', '是什么'}
        keywords = [k for k in keywords if k not in stop]
        if not keywords:
            return []
        # Score each relation by keyword hits in its *description* (primary), then in the
        # endpoint names (secondary) — mirrors the old Cypher ranking, over the in-memory graph.
        g = self.graph
        scored = []
        for u, v, data in g.edges(data=True):
            if u == v:
                continue
            desc = data.get("description", "") or ""
            uname = g.nodes[u].get("name", "")
            vname = g.nodes[v].get("name", "")
            desc_score = sum(1 for k in keywords if k in desc)
            name_score = sum(1 for k in keywords if k in uname or k in vname)
            if desc_score or name_score:
                scored.append((desc_score, name_score, {
                    "source_id": u, "target_id": v,
                    "src_name": uname, "tgt_name": vname,
                    "type": data.get("type", "RELATES_TO"),
                    "properties": {"description": desc},
                }))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [rel for _, _, rel in scored[:limit]]

    def _text_retrieve(self, q: str) -> Tuple[List[str], List[float]]:
        """Return (top text chunks, their rerank relevance scores)."""
        self._log(f"[Text] 查询 ChromaDB: {self._chroma_dir}")
        try:
            docs = [d.page_content for d in self.retriever.invoke(q)]
            docs, scores = rerank_with_scores(q, docs, self.cfg.rerank.top_k)
            self._log(f"[Text] ✓ 检索到 {len(docs)} 段文本（rerank 后）")
            return docs, scores
        except Exception as e:
            print(f"[Text] ✗ ChromaDB 检索失败: {e}")
            return [], []

    def _fuse(self, kg: List[str], txt: List[str]) -> str:
        if self.fusion == "sequential_fuse":
            return fuse_sequential(kg, txt, self.kg_weight)
        if self.fusion == "interleaved_fuse":
            return fuse_interleaved(kg, txt, self.kg_weight)
        return fuse_weighted(kg, txt, self.kg_weight)

    def ask(self, question: str, streaming: bool = True) -> KGRAGResult:
        t0 = time.time()
        nodes, rels, linked = self._kg_retrieve(question)
        kg_ev = _format_kg(nodes, rels)
        txt_chunks, txt_scores = self._text_retrieve(question)
        # rank KG evidence by relevance to question, keep top 15
        kg_ev = _rank_kg_lines(kg_ev, question, top_k=8)
        ctx = self._fuse(kg_ev, txt_chunks)
        # prepend entity summaries — concise, high-signal, always fits
        entity_summary = _format_entity_summaries(linked)
        if entity_summary:
            ctx = entity_summary + "\n\n" + ctx
        # hard truncate total context to ~6000 chars (~2000 tokens)
        max_ctx_chars = int(os.getenv("MAX_CTX_CHARS", "12000"))
        if len(ctx) > max_ctx_chars:
            ctx = ctx[:max_ctx_chars] + "\n...(截断)"
        self._log(f"[融合] KG证据: {len(kg_ev)} 条, 文本段: {len(txt_chunks)} 段, 上下文: {len(ctx)} 字符 → 调用 LLM")
        answer, _ = _generate(
            self.cfg.llm.base_url,
            self.cfg.llm.model,
            question, ctx, streaming,
        )
        # Runtime confidence: grounded in text-retrieval relevance, KG evidence as
        # a weak fallback when the reranker returned no scores.
        confidence = answer_confidence(txt_scores, answer, evidence_count=len(kg_ev))
        return KGRAGResult(
            question=question, answer=answer,
            kg_evidence=kg_ev, text_chunks=txt_chunks,
            linked_entities=linked, subgraph_nodes=nodes, subgraph_rels=rels,
            latency_ms=(time.time() - t0) * 1000,
            fusion_strategy=self.fusion,
            confidence=confidence,
        )

    def ask_sync(self, question: str) -> KGRAGResult:
        return self.ask(question, streaming=False)


# ── Factory ────────────────────────────────────────────────────────────────

def build_pipeline(chroma_dir: str = "chroma_db", verbose: bool = False) -> KGRAGPipeline:
    return KGRAGPipeline(
        chroma_dir=chroma_dir,
        fusion=os.getenv("FUSION_STRATEGY", "weighted_fusion"),
        kg_weight=float(os.getenv("KG_WEIGHT", "0.5")),
        kg_top_k=int(os.getenv("KG_TOP_K", "5")),
        text_top_k=int(os.getenv("TEXT_TOP_K", "5")),
        depth=int(os.getenv("SUBGRAPH_DEPTH", "1")),
        verbose=verbose,
    )
