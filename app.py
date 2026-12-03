#!/usr/bin/env python3
"""Gradio UI for the academic RAG project.

The bundled corpus supports all three systems. Uploaded PDFs use isolated,
content-addressed Vector RAG or GraphRAG indexes under indexed_db/gradio_uploads.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import threading
import time
import urllib.request
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
from dotenv import load_dotenv

from config import load_config
from feedback import record_feedback, summarize_feedback


ROOT = Path(__file__).resolve().parent
UPLOAD_INDEX_ROOT = ROOT / "indexed_db" / "gradio_uploads"
FEEDBACK_PATH = ROOT / "eval_results" / "feedback.jsonl"
LOCAL = "Local SGLang"
DASHSCOPE = "DashScope"
VECTOR = "Vector RAG"
KG_RAG = "KG+RAG"
GRAPH_RAG = "GraphRAG"

load_dotenv(ROOT / ".env")
CFG = load_config()
_MODEL_LOCK = threading.RLock()


def _endpoint_up(url: str, timeout: float = 0.7) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=timeout):
            return True
    except Exception:
        return False


def service_status() -> str:
    services = {
        "LLM": CFG.llm.base_url,
        "Embedding": CFG.embedding.url,
        "Reranker": CFG.rerank.url,
    }
    states = [f"**{name}:** {'online' if _endpoint_up(url) else 'offline'}" for name, url in services.items()]
    cloud = "configured" if os.getenv("DASHSCOPE_API_KEY", "").strip() else "not configured"
    return " · ".join(states) + f"  \n**DashScope:** {cloud}"


def _require_provider(provider: str) -> None:
    if provider == DASHSCOPE:
        if not os.getenv("DASHSCOPE_API_KEY", "").strip():
            raise RuntimeError("DASHSCOPE_API_KEY is not configured in .env.")
        return
    missing = []
    if not _endpoint_up(CFG.llm.base_url):
        missing.append("LLM :30000")
    if not _endpoint_up(CFG.embedding.url):
        missing.append("embedding :30001")
    if missing:
        raise RuntimeError(
            "Local model services are offline: " + ", ".join(missing)
            + ". Start SGLang or select DashScope."
        )


@lru_cache(maxsize=2)
def _models(provider: str):
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    if provider == DASHSCOPE:
        key = os.getenv("DASHSCOPE_API_KEY")
        base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        llm = ChatOpenAI(
            model="qwen3.5-flash", base_url=base, api_key=key,
            temperature=0, max_tokens=512, timeout=120,
            extra_body={"enable_thinking": False},
        )
        embeddings = OpenAIEmbeddings(
            model="text-embedding-v4", base_url=base, api_key=key,
            dimensions=CFG.embedding.dim, check_embedding_ctx_length=False,
            chunk_size=10,
        )
    else:
        llm = ChatOpenAI(
            model=CFG.llm.model, base_url=CFG.llm.base_url, api_key="dummy",
            temperature=0, max_tokens=512, timeout=120,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        embeddings = OpenAIEmbeddings(
            model=CFG.embedding.model, base_url=CFG.embedding.url, api_key="dummy",
            check_embedding_ctx_length=False,
        )
    return llm, embeddings


def _answer_from_context(llm, question: str, passages: list[str]) -> str:
    context = "\n\n".join(passages)
    response = llm.invoke([
        {"role": "system", "content": (
            "Answer using only the provided context. If it is insufficient, reply "
            "exactly: I cannot answer. Be concise."
        )},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"},
    ])
    return str(response.content)


def _select_passages(provider: str, question: str, documents: list[str]) -> list[str]:
    if provider == LOCAL and CFG.rerank.enabled and _endpoint_up(CFG.rerank.url):
        from rerank import rerank
        return rerank(question, documents, CFG.rerank.top_k)
    return documents[: CFG.rerank.top_k]


# ── Retrieved-chunk display ───────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _chunk_sources() -> tuple[dict[str, tuple[str, int]], dict[str, str]]:
    """Map chunk text -> (doc_id, page) across both corpus stores, and doc_id -> title.

    Read straight from the persisted Chroma collections, so no embedding calls.
    """
    import chromadb

    by_text: dict[str, tuple[str, int]] = {}
    first_chunk: dict[str, tuple[int, str]] = {}
    stores = [
        (ROOT / CFG.vectordb.chroma_dir, CFG.vectordb.collection),
        (ROOT / CFG.graphrag.working_dir / "chroma", "graphrag"),
    ]
    for path, name in stores:
        try:
            col = chromadb.PersistentClient(str(path)).get_collection(name)
            rows = col.get(include=["metadatas", "documents"])
        except Exception:
            continue
        for meta, text in zip(rows["metadatas"], rows["documents"]):
            doc_id, page = meta.get("doc_id", "?"), int(meta.get("page", 0) or 0)
            by_text.setdefault(text, (doc_id, page))
            if doc_id not in first_chunk or page < first_chunk[doc_id][0]:
                first_chunk[doc_id] = (page, text)
    titles = {}
    for doc_id, (_, text) in first_chunk.items():
        heading = next((ln.lstrip("# ").strip() for ln in text.splitlines()
                        if ln.startswith("#")), "")
        titles[doc_id] = heading or doc_id
    return by_text, titles


def _source_of(text: str) -> tuple[str, str]:
    by_text, titles = _chunk_sources()
    doc_id, page = by_text.get(text, ("", 0))
    if not doc_id:
        return "Unknown source", ""
    return titles.get(doc_id, doc_id), f"{doc_id} · p.{page}"


def _logit(p: float) -> float:
    """Reranker probability -> log-odds. Qwen3-Reranker probabilities saturate near 1.0,
    so log-odds is what actually separates the top chunks (e.g. 0.9999 -> 9.1, 0.998 -> 6.2)."""
    eps = 1e-6
    p = min(max(float(p), eps), 1 - eps)
    return math.log(p / (1 - p))


def _ranked(question: str, provider: str, candidates: list[str]) -> list[dict]:
    """Rerank all candidates; return the kept top_k as dicts with text, log-odds,
    original (pre-rerank) rank and a bar width relative to the whole candidate set.

    Falls back to candidate order with no scores when the reranker is unavailable."""
    k = CFG.rerank.top_k
    scores: list[float] = []
    if candidates and provider == LOCAL and CFG.rerank.enabled and _endpoint_up(CFG.rerank.url):
        try:
            from rerank import _request_scores
            scores = _request_scores(CFG.rerank, question, candidates)
        except Exception as exc:  # never let display scoring break an answer
            print(f"[ui] rerank scoring failed: {exc}")
    if not scores:
        return [{"text": t, "prior": i + 1, "logit": None, "bar": None, "n": len(candidates)}
                for i, t in enumerate(candidates[:k])]
    logits = [_logit(x) for x in scores]
    lo, hi = min(logits), max(logits)
    span = (hi - lo) or 1.0
    order = sorted(range(len(candidates)), key=lambda i: logits[i], reverse=True)[:k]
    return [{"text": candidates[i], "prior": i + 1, "logit": logits[i],
             "bar": 8 + 92 * (logits[i] - lo) / span, "n": len(candidates)} for i in order]


def _esc(text: str) -> str:
    import html
    return html.escape(text)


_STOP = set("""a an and are as at be been being but by can could did do does for from had has have
how in into is it its itself may more most not of on or our such than that the their them then
there these they this those through to under using via was were what when where which while who
whose why will with within would also each both other only same some very just about based between
first second third used uses use""".split())


def _answer_terms(answer: str) -> set[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", answer or "")
    return {w.lower() for w in words if w.lower() not in _STOP}


def _highlight(text: str, terms: set[str]) -> str:
    """HTML-escape text and wrap words the answer also used in <mark>."""
    out, last = [], 0
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9\-]{3,}", text):
        out.append(_esc(text[last:m.start()]))
        w = m.group(0)
        out.append(f"<mark>{_esc(w)}</mark>" if w.lower() in terms else _esc(w))
        last = m.end()
    out.append(_esc(text[last:]))
    return "".join(out)


def _chunks_html(ranked: list[dict], answer: str = "", kg_facts: list[str] | None = None,
                 prior_label: str = "vector", note: str = "", max_chars: int = 520) -> str:
    """Render retrieved chunks as cards: final rank, rank change, source, relevance, text."""
    terms = _answer_terms(answer)
    docs = {_source_of(r["text"])[0] for r in ranked}
    parts = ['<div class="rag-chunks">']
    head = (f"Retrieved context · {len(ranked)} chunks from {len(docs)} "
            f"paper{'s' if len(docs) != 1 else ''}")
    if note:
        head += f" · {_esc(note)}"
    parts.append(f'<div class="rag-chunks-head">{head}</div>')
    if kg_facts:
        facts = "".join(f"<li>{_highlight(f.strip(), terms)}</li>" for f in kg_facts[:8])
        parts.append('<div class="rag-card rag-kg"><div class="rag-meta">'
                     '<span class="rag-rank">KG</span><span class="rag-title">'
                     'Knowledge-graph facts fused into the prompt</span></div>'
                     f'<ul class="rag-facts">{facts}</ul></div>')
    for i, r in enumerate(ranked):
        title, where = _source_of(r["text"])
        move = ""
        if r["logit"] is not None:
            delta = r["prior"] - (i + 1)
            cls = "up" if delta > 0 else ("down" if delta < 0 else "same")
            arrow = {"up": "▲", "down": "▼", "same": "="}[cls]
            move = (f'<span class="rag-move rag-{cls}" title="rank before reranking">'
                    f'{arrow} {prior_label} #{r["prior"]}</span>')
            score = (f'<span class="rag-score" title="reranker log-odds (higher = more relevant)">'
                     f'<span class="rag-bar"><span style="width:{r["bar"]:.0f}%"></span></span>'
                     f'{r["logit"]:+.1f}</span>')
        else:
            score = ""
        body = " ".join(r["text"].split())
        if len(body) > max_chars:
            body = body[:max_chars].rsplit(" ", 1)[0] + " …"
        parts.append(
            '<div class="rag-card"><div class="rag-meta">'
            f'<span class="rag-rank">#{i + 1}</span>{move}'
            f'<span class="rag-title">{_esc(title)}</span>'
            f'<span class="rag-where">{_esc(where)}</span>{score}</div>'
            f'<div class="rag-text">{_highlight(body, terms)}</div></div>'
        )
    parts.append("</div>")
    return "".join(parts)


_PALETTE = ["#6366f1", "#10b981", "#f59e0b", "#ef4444", "#06b6d4", "#a855f7", "#84cc16", "#ec4899"]


def _short_title(title: str) -> str:
    head = title.split(":")[0].strip()
    words = head.split()
    return head if len(words) <= 4 else " ".join(words[:4]) + "…"


def _graph_iframe(nodes: list[dict], edges: list[dict], height: int = 440,
                  spread: float = 1.0) -> str:
    """Render nodes/edges as an interactive vis-network graph (pyvis) inside an iframe.

    nodes: {id, label, title, color, size, border}; edges: {source, target, label, width}.
    """
    import html
    from pyvis.network import Network

    net = Network(height=f"{height - 10}px", width="100%", directed=True,
                  cdn_resources="remote", bgcolor="#ffffff")
    for n in nodes:
        net.add_node(n["id"], label=n["label"], title=n.get("title", ""), color={
            "background": n["color"], "border": n.get("border", n["color"]),
            "highlight": {"background": n["color"], "border": "#111827"}},
            size=n.get("size", 14), borderWidth=n.get("border_width", 1),
            font={"size": 20, "face": "Inter, sans-serif", "strokeWidth": 3, "strokeColor": "#ffffff"})
    ids = {n["id"] for n in nodes}
    for e in edges:
        if e["source"] in ids and e["target"] in ids:
            net.add_edge(e["source"], e["target"], title=e.get("label", ""),
                         label=e.get("label", ""), width=e.get("width", 1),
                         color="#9ca3af", font={"size": 12, "color": "#6b7280", "strokeWidth": 3},
                         arrows="to" if e.get("directed", True) else "")
    net.set_options("""{"physics": {"solver": "forceAtlas2Based",
        "forceAtlas2Based": {"gravitationalConstant": %d, "centralGravity": 0.04,
                             "springLength": %d, "avoidOverlap": 0.8},
        "stabilization": {"iterations": 300, "fit": true}},
        "interaction": {"hover": true, "navigationButtons": false}}""" % (
        int(-45 * spread), int(70 * spread)))
    page = net.generate_html(notebook=False)
    return (f'<iframe srcdoc="{html.escape(page)}" style="width:100%;height:{height}px;'
            f'border:1px solid var(--border-color-primary);border-radius:10px"></iframe>')


def _kg_graph_html(result) -> str:
    """Entity subgraph KG+RAG pulled for the question; linked (seed) entities highlighted."""
    linked = {e.get("id") for e in result.linked_entities}
    types = sorted({n.get("type", "") for n in result.subgraph_nodes})
    type_palette = [c for c in _PALETTE if c != "#f59e0b"]  # amber is reserved for linked seeds
    color = {t: type_palette[i % len(type_palette)] for i, t in enumerate(types)}
    nodes = []
    for n in result.subgraph_nodes:
        seed = n["id"] in linked
        nodes.append({"id": n["id"], "label": n.get("name", n["id"]),
                      "title": f'{n.get("type", "")}{" · linked from the question" if seed else ""}',
                      "color": "#fbbf24" if seed else color.get(n.get("type", ""), "#94a3b8"),
                      "border": "#b45309" if seed else None, "border_width": 3 if seed else 1,
                      "size": 30 if seed else 16})
    edges = [{"source": r["source_id"], "target": r["target_id"], "label": r.get("type", "")}
             for r in result.subgraph_rels]
    legend = " · ".join(f'<span style="color:{c}">●</span> {_esc(t or "entity")}'
                        for t, c in color.items())
    return (f'<div class="rag-graph-head"><b>Knowledge-graph subgraph</b> · {len(nodes)} entities, '
            f'{len(edges)} relations · <span style="color:#f59e0b">●</span> linked from the question · '
            f'{legend}</div>' + _graph_iframe(nodes, edges, height=540, spread=2.2))


def _graphrag_graph_html(engine, path: list, kept_texts: set[str]) -> str:
    """Chunk-similarity graph GraphRAG traversed; chunks kept after reranking highlighted."""
    g = engine.graph
    order = {n: i + 1 for i, n in enumerate(path)}
    papers: dict[str, str] = {}
    nodes = []
    for n in path:
        text = g.nodes[n]["content"]
        title, where = _source_of(text)
        short = _short_title(title)
        papers.setdefault(short, _PALETTE[len(papers) % len(_PALETTE)])
        kept = text in kept_texts
        page = where.split("p.")[-1] if "p." in where else "?"
        nodes.append({"id": str(n), "label": f"#{order[n]} p.{page}",
                      "title": f"{title} · {where}\n\n{' '.join(text.split())[:300]}…",
                      "color": papers[short], "border": "#111827" if kept else None,
                      "border_width": 5 if kept else 1, "size": 30 if kept else 15})
    edges = []
    for u in path:
        for v in path:
            if str(u) < str(v) and g.has_edge(u, v):
                w = float(g.edges[u, v].get("weight", 0.5) or 0.5)
                edges.append({"source": str(u), "target": str(v), "label": "",
                              "width": 1 + 3 * w, "directed": False})
    legend = " · ".join(f'<span style="color:{c}">●</span> {_esc(t)}' for t, c in papers.items())
    return (f'<div class="rag-graph-head"><b>GraphRAG traversal</b> · {len(nodes)} chunks visited '
            f'(#n = visit order), {len(edges)} similarity edges · big nodes = kept after reranking · '
            f'{legend}</div>' + _graph_iframe(nodes, edges))


CHUNK_CSS = """
.rag-chunks-head {font-weight:600; margin:4px 0 8px; opacity:.8}
.rag-card {border:1px solid var(--border-color-primary); border-radius:10px; padding:10px 12px;
           margin-bottom:8px; background:var(--block-background-fill)}
.rag-kg {border-left:4px solid #f59e0b}
.rag-meta {display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-size:13px; margin-bottom:6px}
.rag-rank {font-weight:700; color:var(--color-accent); min-width:24px}
.rag-move {font-family:var(--font-mono); font-size:11px; padding:1px 6px; border-radius:6px}
.rag-up {background:rgba(16,185,129,.15); color:#059669}
.rag-down {background:rgba(239,68,68,.12); color:#dc2626}
.rag-same {background:var(--border-color-primary); opacity:.8}
.rag-title {font-weight:600}
.rag-where {opacity:.65; font-family:var(--font-mono); font-size:12px}
.rag-score {margin-left:auto; display:flex; align-items:center; gap:6px; font-family:var(--font-mono);
            font-size:12px}
.rag-bar {display:inline-block; width:90px; height:7px; border-radius:4px;
          background:var(--border-color-primary); overflow:hidden}
.rag-bar span {display:block; height:100%; background:var(--color-accent)}
.rag-text {font-size:13px; line-height:1.55; opacity:.92}
.rag-text mark, .rag-facts mark {background:rgba(250,204,21,.35); color:inherit; padding:0 1px;
                                 border-radius:3px}
.rag-facts {margin:0; padding-left:18px; font-size:13px; line-height:1.5}
.rag-col-answer {min-height:110px}
.rag-graph-head {font-size:13px; margin:4px 0 6px; opacity:.85}
"""


@lru_cache(maxsize=2)
def _corpus_vector_store(provider: str):
    from langchain_chroma import Chroma

    _, embeddings = _models(provider)
    return Chroma(
        persist_directory=str(ROOT / CFG.vectordb.chroma_dir),
        collection_name=CFG.vectordb.collection,
        embedding_function=embeddings,
    )


@lru_cache(maxsize=2)
def _corpus_graph_engine(provider: str):
    from graphrag import core
    from graphrag.query import QueryEngine

    llm, embeddings = _models(provider)
    graph, store = core.load_index(CFG, embeddings)
    return QueryEngine(graph, store, llm, CFG)


@lru_cache(maxsize=2)
def _kg_pipeline(provider: str):
    """Build a KG pipeline while supplying provider-aware model clients."""
    import rag.kg_rag as kg
    from langchain_chroma import Chroma

    llm, embeddings = _models(provider)
    pipe = kg.KGRAGPipeline(chroma_dir=CFG.vectordb.chroma_dir)
    pipe._retriever = Chroma(
        persist_directory=str(ROOT / CFG.vectordb.chroma_dir),
        collection_name=CFG.vectordb.collection,
        embedding_function=embeddings,
    ).as_retriever(search_kwargs={"k": CFG.rerank.top_n})
    pipe._ui_llm = llm
    return pipe


def _ask_kg(question: str, provider: str, strategy: str, kg_weight: float):
    import rag.kg_rag as kg

    pipe = _kg_pipeline(provider)
    pipe.fusion = strategy
    pipe.kg_weight = float(kg_weight)
    original_llm = kg._build_llm
    original_link = kg.link_entities
    original_rerank = kg.rerank_with_scores

    # The existing KG module uses module-level factories. UI requests are serialized,
    # and the patch is restored immediately after this call.
    kg._build_llm = lambda *_args, **_kwargs: pipe._ui_llm
    if provider == DASHSCOPE:
        kg.link_entities = lambda graph, question, top_k=5, **_kwargs: original_link(
            graph, question, top_k=top_k
        )
        kg.rerank_with_scores = lambda _q, docs, top_k: (docs[:top_k], [])
    try:
        result = pipe.ask_sync(question)
    finally:
        kg._build_llm = original_llm
        kg.link_entities = original_link
        kg.rerank_with_scores = original_rerank
    return result


def _run_method(question: str, method: str, provider: str, strategy: str, kg_weight: float,
                max_chars: int = 520, with_graph: bool = True) -> tuple[str, str, str, dict[str, Any]]:
    """Answer one question with one method; return (answer, chunks_html, graph_html, details)."""
    started = time.perf_counter()
    graph = ""
    with _MODEL_LOCK:
        if method == VECTOR:
            llm, _ = _models(provider)
            docs = _corpus_vector_store(provider).similarity_search(question, k=CFG.rerank.top_n)
            ranked = _ranked(question, provider, [d.page_content for d in docs])
            answer = _answer_from_context(llm, question, [r["text"] for r in ranked])
            details: dict[str, Any] = {"retrieved_chunks": len(docs), "context_chunks": len(ranked)}
            chunks = _chunks_html(ranked, answer, prior_label="vector", max_chars=max_chars,
                                  note=f"reranked from {len(docs)} vector hits")
        elif method == KG_RAG:
            result = _ask_kg(question, provider, strategy, kg_weight)
            answer = result.answer
            details = {
                "confidence": round(result.confidence, 3),
                "linked_entities": [e.get("name", "") for e in result.linked_entities],
                "graph_edges": len(result.subgraph_rels),
                "text_chunks": len(result.text_chunks),
            }
            # Same retriever + reranker the pipeline used, so the kept chunks match its context.
            hits = [d.page_content for d in _kg_pipeline(provider).retriever.invoke(question)]
            ranked = _ranked(question, provider, hits) if hits else \
                _ranked(question, provider, list(result.text_chunks))
            chunks = _chunks_html(ranked, answer, kg_facts=list(result.kg_evidence),
                                  prior_label="vector", max_chars=max_chars,
                                  note=f"{len(result.kg_evidence)} graph facts + text")
            if with_graph and result.subgraph_nodes:
                graph = _kg_graph_html(result)
        else:
            engine = _corpus_graph_engine(provider)
            answer, path, content = engine.query(question)
            details = {"graph_nodes_visited": len(path)}
            ranked = _ranked(question, provider, [content[n] for n in path])
            chunks = _chunks_html(ranked, answer, prior_label="visit", max_chars=max_chars,
                                  note=f"reranked from {len(path)} nodes visited by graph traversal")
            if with_graph and path:
                graph = _graphrag_graph_html(engine, path, {r["text"] for r in ranked})
    details.update({
        "method": method, "provider": provider,
        "latency_ms": round((time.perf_counter() - started) * 1000),
    })
    return answer, chunks, graph, details


def ask_corpus(question: str, method: str, provider: str, strategy: str, kg_weight: float):
    question = (question or "").strip()
    if not question:
        raise gr.Error("Enter a question first.")
    try:
        _require_provider(provider)
        answer, chunks, graph, details = _run_method(question, method, provider, strategy, kg_weight)
        feedback_state = {"question": question, "answer": answer, **details}
        return answer, chunks, graph, details, feedback_state
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def compare_methods(question: str, provider: str, strategy: str, kg_weight: float):
    """Run all three methods on one question for a side-by-side view."""
    question = (question or "").strip()
    if not question:
        raise gr.Error("Enter a question first.")
    try:
        _require_provider(provider)
        outputs = []
        for method in (VECTOR, KG_RAG, GRAPH_RAG):
            answer, chunks, _, details = _run_method(question, method, provider, strategy,
                                                     kg_weight, max_chars=260, with_graph=False)
            outputs += [f"{answer}\n\n<sub>{details['latency_ms']} ms</sub>", chunks]
        return outputs
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def _pdf_chunks(pdf_path: str, pages: int):
    """Extract born-digital PDF text without requiring the optional local VLM."""
    import fitz
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pdf = fitz.open(pdf_path)
    limit = len(pdf) if not pages else min(len(pdf), int(pages))
    documents = [
        Document(page_content=pdf[i].get_text("text").strip(),
                 metadata={"doc_id": Path(pdf_path).name, "page": i + 1})
        for i in range(limit)
    ]
    documents = [doc for doc in documents if doc.page_content]
    pdf.close()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CFG.graphrag.chunk_size,
        chunk_overlap=CFG.graphrag.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def _upload_work_dir(pdf_path: str, method: str, provider: str, pages: int) -> Path:
    digest = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:16]
    method_key = "vector" if method == VECTOR else "graphrag"
    provider_key = "local" if provider == LOCAL else "dashscope"
    pages_key = f"pages-{pages}" if pages else "all-pages"
    return UPLOAD_INDEX_ROOT / digest / provider_key / method_key / pages_key


def index_pdf(pdf_path: str | None, method: str, provider: str, pages: int,
              progress=gr.Progress()):
    if not pdf_path:
        raise gr.Error("Upload a PDF first.")
    if Path(pdf_path).suffix.lower() != ".pdf":
        raise gr.Error("Only PDF files are supported.")
    try:
        _require_provider(provider)
        page_count = int(pages)
        work_dir = _upload_work_dir(pdf_path, method, provider, page_count)
        llm, embeddings = _models(provider)
        progress(0.1, desc="Extracting PDF text")
        chunks = _pdf_chunks(pdf_path, page_count)
        if not chunks:
            raise RuntimeError("No text was extracted. This may be a scanned PDF requiring OCR.")

        with _MODEL_LOCK:
            if method == VECTOR:
                from langchain_chroma import Chroma

                work_dir.mkdir(parents=True, exist_ok=True)
                store = Chroma(collection_name="uploaded_pdf", persist_directory=str(work_dir),
                               embedding_function=embeddings)
                if store._collection.count() == 0:
                    progress(0.45, desc=f"Embedding {len(chunks)} chunks")
                    store.add_documents(chunks)
            else:
                from graphrag import core

                graph_path = work_dir / core.GRAPH_FILE
                chroma_path = work_dir / core.CHROMA_SUBDIR
                if not graph_path.exists() or not chroma_path.exists():
                    progress(0.35, desc=f"Building GraphRAG from {len(chunks)} chunks")
                    upload_cfg = replace(CFG, graphrag=replace(CFG.graphrag, working_dir=str(work_dir)))
                    core.build_and_save(chunks, upload_cfg, llm, embeddings)

        state = {"work_dir": str(work_dir), "method": method, "provider": provider,
                 "filename": Path(pdf_path).name, "chunks": len(chunks)}
        return state, f"Ready: **{Path(pdf_path).name}** · {method} · {len(chunks)} chunks"
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def ask_pdf(question: str, index_state: dict | None):
    question = (question or "").strip()
    if not question:
        raise gr.Error("Enter a question first.")
    if not index_state:
        raise gr.Error("Index a PDF first.")
    started = time.perf_counter()
    try:
        provider = index_state["provider"]
        _require_provider(provider)
        llm, embeddings = _models(provider)
        work_dir = Path(index_state["work_dir"])
        with _MODEL_LOCK:
            if index_state["method"] == VECTOR:
                from langchain_chroma import Chroma

                store = Chroma(collection_name="uploaded_pdf", persist_directory=str(work_dir),
                               embedding_function=embeddings)
                docs = store.similarity_search(question, k=CFG.rerank.top_n)
                passages = _select_passages(provider, question, [d.page_content for d in docs])
                answer = _answer_from_context(llm, question, passages)
                details = {"retrieved_chunks": len(docs), "context_chunks": len(passages)}
            else:
                from graphrag import core
                from graphrag.query import QueryEngine

                upload_cfg = replace(CFG, graphrag=replace(CFG.graphrag, working_dir=str(work_dir)))
                graph, store = core.load_index(upload_cfg, embeddings)
                answer, path, _ = QueryEngine(graph, store, llm, upload_cfg).query(question)
                details = {"graph_nodes_visited": len(path)}
        details.update({
            "file": index_state["filename"], "method": index_state["method"],
            "provider": provider, "latency_ms": round((time.perf_counter() - started) * 1000),
        })
        feedback_state = {"question": question, "answer": answer, **details}
        return answer, details, feedback_state
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def save_feedback(vote: str, state: dict | None) -> str:
    if not state:
        return "Ask a question before submitting feedback."
    record_feedback(FEEDBACK_PATH, {**state, "vote": vote})
    stats = summarize_feedback(FEEDBACK_PATH)
    return f"Saved {'👍' if vote == 'up' else '👎'} · {stats['total']} total · {stats['up_rate']:.0%} helpful"


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Academic RAG") as demo:
        gr.Markdown("# Academic RAG\nAsk the bundled research corpus or index your own PDF.")
        with gr.Row():
            status = gr.Markdown(service_status())
            refresh = gr.Button("Refresh services", size="sm")
        refresh.click(service_status, outputs=status)

        feedback_state = gr.State()
        with gr.Tabs():
            with gr.Tab("Bundled corpus"):
                with gr.Row():
                    corpus_method = gr.Radio([VECTOR, KG_RAG, GRAPH_RAG], value=GRAPH_RAG,
                                             label="RAG method")
                    corpus_provider = gr.Radio([LOCAL, DASHSCOPE], value=LOCAL,
                                               label="Model service")
                with gr.Accordion("KG+RAG settings", open=False):
                    strategy = gr.Dropdown(
                        ["weighted_fusion", "sequential_fuse", "interleaved_fuse"],
                        value="weighted_fusion", label="Fusion strategy",
                    )
                    kg_weight = gr.Slider(0, 1, value=0.5, step=0.05, label="KG weight")
                corpus_question = gr.Textbox(
                    label="Question", placeholder="What does the paper propose?", lines=2
                )
                corpus_ask = gr.Button("Ask", variant="primary")
                corpus_answer = gr.Markdown()
                corpus_graph = gr.HTML()
                corpus_chunks = gr.HTML()
                with gr.Accordion("Retrieval details", open=False):
                    corpus_details = gr.JSON(label="Retrieval details")
                corpus_ask.click(
                    ask_corpus,
                    [corpus_question, corpus_method, corpus_provider, strategy, kg_weight],
                    [corpus_answer, corpus_chunks, corpus_graph, corpus_details, feedback_state],
                    concurrency_limit=1,
                )
                corpus_question.submit(
                    ask_corpus,
                    [corpus_question, corpus_method, corpus_provider, strategy, kg_weight],
                    [corpus_answer, corpus_chunks, corpus_graph, corpus_details, feedback_state],
                    concurrency_limit=1,
                )

            with gr.Tab("Compare methods"):
                gr.Markdown("Ask once; Vector RAG, KG+RAG and GraphRAG answer side by side. "
                            "▲/▼ shows how far the reranker moved each chunk; "
                            "highlighted words also appear in the answer.")
                with gr.Row():
                    cmp_question = gr.Textbox(label="Question", lines=1, scale=5,
                                              placeholder="How do these papers use large language models?")
                    cmp_provider = gr.Radio([LOCAL, DASHSCOPE], value=LOCAL,
                                            label="Model service", scale=2)
                cmp_ask = gr.Button("Compare", variant="primary")
                cmp_outputs = []
                with gr.Row(equal_height=False):
                    for label in (VECTOR, KG_RAG, GRAPH_RAG):
                        with gr.Column():
                            gr.Markdown(f"### {label}")
                            cmp_outputs.append(gr.Markdown(elem_classes="rag-col-answer"))
                            cmp_outputs.append(gr.HTML())
                cmp_ask.click(compare_methods, [cmp_question, cmp_provider, strategy, kg_weight],
                              cmp_outputs, concurrency_limit=1)
                cmp_question.submit(compare_methods, [cmp_question, cmp_provider, strategy, kg_weight],
                                    cmp_outputs, concurrency_limit=1)

            with gr.Tab("Upload PDF"):
                gr.Markdown("Uploaded PDFs support Vector RAG and GraphRAG. Indexes are reused by file content.")
                upload = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
                with gr.Row():
                    upload_method = gr.Radio([VECTOR, GRAPH_RAG], value=VECTOR, label="RAG method")
                    upload_provider = gr.Radio([LOCAL, DASHSCOPE], value=LOCAL,
                                               label="Model service")
                    page_limit = gr.Number(value=0, precision=0, minimum=0,
                                           label="Page limit (0 = all)")
                index_button = gr.Button("Index PDF", variant="primary")
                index_state = gr.State()
                index_status = gr.Markdown("No PDF indexed yet.")
                index_button.click(
                    index_pdf,
                    [upload, upload_method, upload_provider, page_limit],
                    [index_state, index_status],
                    concurrency_limit=1,
                )
                upload_question = gr.Textbox(label="Question about this PDF", lines=2)
                upload_ask = gr.Button("Ask", variant="primary")
                upload_answer = gr.Markdown()
                upload_details = gr.JSON(label="Retrieval details")
                upload_ask.click(
                    ask_pdf, [upload_question, index_state],
                    [upload_answer, upload_details, feedback_state], concurrency_limit=1,
                )
                upload_question.submit(
                    ask_pdf, [upload_question, index_state],
                    [upload_answer, upload_details, feedback_state], concurrency_limit=1,
                )

        with gr.Row():
            helpful = gr.Button("👍 Helpful")
            unhelpful = gr.Button("👎 Not helpful")
        feedback_status = gr.Markdown()
        helpful.click(lambda state: save_feedback("up", state), feedback_state, feedback_status)
        unhelpful.click(lambda state: save_feedback("down", state), feedback_state, feedback_status)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Academic RAG Gradio UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    build_demo().queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        theme=gr.themes.Soft(), css=CHUNK_CSS,
    )


if __name__ == "__main__":
    main()
