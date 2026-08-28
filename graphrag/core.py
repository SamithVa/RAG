"""GraphRAG build side: models, concept extraction, graph construction, persistence.

The graph nodes are document chunks; edges connect chunks whose embeddings are
similar (cosine > edges_threshold), weighted by similarity + shared concepts.
The built graph is persisted as GraphML and the chunks are stored in a Chroma
collection (with each chunk's ``node_id`` in its metadata) so the query side can
map a retrieved chunk straight back to a graph node.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import networkx as nx
import numpy as np
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from tqdm import tqdm

from config import AppConfig, load_config

GRAPH_FILE = "graph.graphml"
CHROMA_SUBDIR = "chroma"
COLLECTION = "graphrag"


# ── Models (local SGLang via OpenAI-compatible API) ───────────────────────────

def build_llm():
    from langchain_openai import ChatOpenAI

    cfg = load_config().llm
    return ChatOpenAI(
        model=cfg.model, base_url=cfg.base_url, api_key="dummy",
        temperature=0, timeout=120,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def build_embeddings():
    from langchain_openai import OpenAIEmbeddings

    cfg = load_config().embedding
    return OpenAIEmbeddings(
        model=cfg.model, base_url=cfg.url, api_key="dummy",
        check_embedding_ctx_length=False,
    )


# ── Concept extraction (spaCy named entities + LLM key concepts) ──────────────

class Concepts(BaseModel):
    concepts_list: List[str] = Field(default_factory=list, description="List of key concepts")


_CONCEPT_PROMPT = ChatPromptTemplate.from_messages([
    ("human", "Extract key concepts (excluding named entities) from the following "
              "text:\n\n{text}\n\nKey concepts:"),
])

_ENTITY_LABELS = {"PERSON", "ORG", "GPE", "WORK_OF_ART"}


def _load_spacy_model():
    import spacy

    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        print("Downloading spaCy model en_core_web_sm ...")
        from spacy.cli import download

        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


class ConceptExtractor:
    """spaCy NER + LLM key-concept extraction, with an in-process cache."""

    def __init__(self, llm, workers: int = 4):
        self.llm = llm
        self.workers = max(1, workers)
        self.nlp = _load_spacy_model()
        self._cache: dict[str, list[str]] = {}
        # Primary path: structured output via JSON schema (SGLang guided decoding).
        self._chain = _CONCEPT_PROMPT | llm.with_structured_output(Concepts, method="json_schema")

    def _general_concepts(self, text: str) -> list[str]:
        try:
            return list(self._chain.invoke({"text": text}).concepts_list)
        except Exception:
            # Fallback: plain prompt, one concept per line (no structured-output support).
            try:
                raw = self.llm.invoke(
                    "List the key concepts in the following text, one per line, no "
                    f"numbering:\n\n{text}"
                ).content
                return [ln.strip("-* \t") for ln in raw.splitlines() if ln.strip()]
            except Exception:
                return []

    def extract(self, text: str) -> list[str]:
        if text in self._cache:
            return self._cache[text]
        doc = self.nlp(text)
        named = [ent.text for ent in doc.ents if ent.label_ in _ENTITY_LABELS]
        concepts = list(set(named + self._general_concepts(text)))
        self._cache[text] = concepts
        return concepts

    def extract_all(self, texts: list[str]) -> list[list[str]]:
        """Concepts for each text, in input order (threaded, with a progress bar)."""
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return list(tqdm(ex.map(self.extract, texts), total=len(texts),
                             desc="Extracting concepts"))


# ── Graph construction ────────────────────────────────────────────────────────

def _cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.clip(norms, 1e-12, None)
    return normalized @ normalized.T


def _edge_weight(shared: int, max_possible: int, similarity: float,
                 alpha: float, beta: float) -> float:
    norm_shared = shared / max_possible if max_possible > 0 else 0.0
    return alpha * similarity + beta * norm_shared


def build_graph(texts: list[str], embeddings: np.ndarray, concepts: list[list[str]],
                cfg: AppConfig) -> nx.Graph:
    """Build the chunk-similarity graph. Pure (no I/O) so it is unit-testable."""
    g = cfg.graphrag
    graph = nx.Graph()
    for i, text in enumerate(texts):
        graph.add_node(i, content=text, concepts=list(concepts[i]))

    sim = _cosine_similarity_matrix(np.asarray(embeddings, dtype=float))
    n = len(texts)
    for i in tqdm(range(n), desc="Building edges"):
        for j in range(i + 1, n):
            score = float(sim[i][j])
            if score <= g.edges_threshold:
                continue
            shared = set(concepts[i]) & set(concepts[j])
            max_possible = min(len(concepts[i]), len(concepts[j]))
            weight = _edge_weight(len(shared), max_possible, score, g.alpha, g.beta)
            graph.add_edge(i, j, weight=weight, similarity=score,
                           shared_concepts=list(shared))
    return graph


# ── Persistence ───────────────────────────────────────────────────────────────

def save_graph(graph: nx.Graph, working_dir: str | Path) -> Path:
    """Write the graph to GraphML (list attrs JSON-encoded — GraphML is scalar-only)."""
    working_dir = Path(working_dir)
    working_dir.mkdir(parents=True, exist_ok=True)
    g = graph.copy()
    for _, data in g.nodes(data=True):
        data["concepts"] = json.dumps(data.get("concepts", []))
    for _, _, data in g.edges(data=True):
        if "shared_concepts" in data:
            data["shared_concepts"] = json.dumps(data["shared_concepts"])
    path = working_dir / GRAPH_FILE
    nx.write_graphml(g, path)
    return path


def load_graph(working_dir: str | Path) -> nx.Graph:
    path = Path(working_dir) / GRAPH_FILE
    if not path.exists():
        raise FileNotFoundError(f"No graph at {path}. Run build_graphrag.py first.")
    graph = nx.read_graphml(path)
    graph = nx.relabel_nodes(graph, int)  # GraphML node ids load as strings
    for _, data in graph.nodes(data=True):
        data["concepts"] = json.loads(data.get("concepts", "[]"))
    for _, _, data in graph.edges(data=True):
        if "shared_concepts" in data:
            data["shared_concepts"] = json.loads(data["shared_concepts"])
    return graph


def build_vector_store(chunks: list[Document], embedding_model, working_dir: str | Path,
                       batch_size: int = 20):
    """Persisted Chroma over the chunks (batched, with a progress bar).

    Each chunk must already carry its ``node_id`` metadata.
    """
    from langchain_chroma import Chroma

    persist_dir = str(Path(working_dir) / CHROMA_SUBDIR)
    vs = Chroma(embedding_function=embedding_model, collection_name=COLLECTION,
                persist_directory=persist_dir)
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
        vs.add_documents(chunks[i:i + batch_size])
    return vs


def embeddings_from_store(vector_store, n: int) -> np.ndarray:
    """Pull the stored embeddings back, ordered by ``node_id`` (avoids re-embedding)."""
    data = vector_store.get(include=["embeddings", "metadatas"])
    ordered: list = [None] * n
    for meta, emb in zip(data["metadatas"], data["embeddings"]):
        ordered[int(meta["node_id"])] = emb
    return np.asarray(ordered, dtype=float)


def load_vector_store(working_dir: str | Path, embedding_model):
    from langchain_chroma import Chroma

    persist_dir = Path(working_dir) / CHROMA_SUBDIR
    if not persist_dir.exists():
        raise FileNotFoundError(f"No vector store at {persist_dir}. Run build_graphrag.py first.")
    return Chroma(
        collection_name=COLLECTION, persist_directory=str(persist_dir),
        embedding_function=embedding_model,
    )


def load_index(cfg: AppConfig, embedding_model):
    """Load the persisted graph + Chroma vector store for querying."""
    wd = cfg.graphrag.working_dir
    return load_graph(wd), load_vector_store(wd, embedding_model)


# ── Build orchestration ───────────────────────────────────────────────────────

def build_and_save(chunks: list[Document], cfg: AppConfig, llm, embedding_model):
    """Embed + extract concepts + build graph, then persist graph and vector store.

    Each chunk is tagged with ``node_id`` (its index) before being stored so the
    query side can map retrieved chunks back to graph nodes. Chunks are embedded once
    (into Chroma); those vectors are pulled back out to build the similarity graph.
    """
    for i, chunk in enumerate(chunks):
        chunk.metadata["node_id"] = i
    texts = [c.page_content for c in chunks]

    vector_store = build_vector_store(chunks, embedding_model, cfg.graphrag.working_dir,
                                      cfg.vectordb.batch_size)
    embeddings = embeddings_from_store(vector_store, len(chunks))

    concepts = ConceptExtractor(llm, cfg.workers).extract_all(texts)
    graph = build_graph(texts, embeddings, concepts, cfg)

    save_graph(graph, cfg.graphrag.working_dir)
    return graph, vector_store


# ── Visualization (pyvis HTML, matching build_kg.py) ──────────────────────────

def visualize(graph: nx.Graph, out_html: str | Path) -> Path:
    from pyvis.network import Network

    net = Network(height="800px", width="100%")
    viz = nx.Graph()
    for node, data in graph.nodes(data=True):
        concepts = data.get("concepts", [])
        label = concepts[0] if concepts else str(node)
        title = (data.get("content", "") or "")[:200]
        viz.add_node(node, label=str(label), title=title)
    for u, v, data in graph.edges(data=True):
        viz.add_edge(u, v, value=float(data.get("weight", 0.5)))
    net.from_nx(viz)
    out_html = Path(out_html)
    net.save_graph(str(out_html))
    return out_html
