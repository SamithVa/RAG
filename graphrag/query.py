"""GraphRAG query side: seed → gather related chunks via the graph → rerank → answer.

The graph traversal (Dijkstra-like, strongest connections first) gathers a bounded
set of chunks related to the seed matches. Those candidates are then **reranked** and
only the top few feed a **concise, grounded** answer. Reranking + the gather cap keep
the context precise — without them, dense-graph traversal dilutes the context with
tangential chunks, which hurts accuracy and invites hallucination on unanswerable
questions.
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Tuple

import networkx as nx
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import AppConfig, load_config
from graphrag import core
from rerank import rerank

_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You answer questions using ONLY the provided context. If the context "
               "does not contain the answer, reply exactly: I cannot answer. "
               "Be concise — at most two sentences."),
    ("human", "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"),
])


def _normalize_concept(concept: str) -> str:
    return " ".join(concept.lower().split())


class QueryEngine:
    def __init__(self, graph: nx.Graph, vector_store, llm, cfg: AppConfig):
        self.graph = graph
        self.vector_store = vector_store
        self.cfg = cfg
        # Cap generation length: the gather step can be large, but answers stay short.
        self._answer_chain = _ANSWER_PROMPT | llm.bind(max_tokens=256) | StrOutputParser()

    def _retrieve_seeds(self, query: str) -> List[Tuple[int, float]]:
        """Most-relevant chunks as (node_id, similarity in (0, 1])."""
        results = self.vector_store.similarity_search_with_relevance_scores(
            query, k=self.cfg.graphrag.retrieve_k)
        seeds = []
        for doc, score in results:
            if "node_id" in doc.metadata:
                seeds.append((int(doc.metadata["node_id"]), max(1e-6, float(score))))
        return seeds

    def _gather(self, seeds: List[Tuple[int, float]]) -> List[int]:
        """Traverse the graph (strongest connections first) to collect candidate
        chunk node-ids in priority order, capped to bound dilution and latency."""
        max_nodes = max(self.cfg.graphrag.retrieve_k, self.cfg.rerank.top_n)
        path: list[int] = []
        visited_concepts: set[str] = set()
        distances: dict[int, float] = {}
        pq: list[tuple[float, int]] = []
        for node, sim in seeds:
            distances[node] = 1.0 / sim
            heapq.heappush(pq, (1.0 / sim, node))

        while pq and len(path) < max_nodes:
            priority, node = heapq.heappop(pq)
            if priority > distances.get(node, float("inf")) or node in path:
                continue
            path.append(node)

            node_concepts = {_normalize_concept(c) for c in self.graph.nodes[node].get("concepts", [])}
            if node_concepts.issubset(visited_concepts):
                continue
            visited_concepts |= node_concepts
            for neighbor in self.graph.neighbors(node):
                weight = self.graph[node][neighbor].get("weight", 0.0)
                if weight <= 0:
                    continue
                distance = priority + (1.0 / weight)
                if distance < distances.get(neighbor, float("inf")):
                    distances[neighbor] = distance
                    heapq.heappush(pq, (distance, neighbor))
        return path

    def query(self, question: str) -> Tuple[str, List[int], Dict[int, str]]:
        seeds = self._retrieve_seeds(question)
        path = self._gather(seeds)
        content = {n: self.graph.nodes[n]["content"] for n in path}

        candidates = [content[n] for n in path] or \
            [self.graph.nodes[n]["content"] for n, _ in seeds]
        # Rerank the gathered chunks and keep only the most relevant (de-dilute the context).
        passages = rerank(question, candidates, self.cfg.rerank.top_k)
        answer = self._answer_chain.invoke({"context": "\n\n".join(passages), "query": question})
        return answer, path, content


# ── Orchestrator + lazy module-level entry point ──────────────────────────────

class GraphRAG:
    def __init__(self, engine: QueryEngine):
        self.engine = engine

    @classmethod
    def load(cls, cfg: AppConfig | None = None) -> "GraphRAG":
        cfg = cfg or load_config()
        embeddings = core.build_embeddings()
        graph, vector_store = core.load_index(cfg, embeddings)
        return cls(QueryEngine(graph, vector_store, core.build_llm(), cfg))

    def query(self, question: str) -> str:
        answer, _path, _content = self.engine.query(question)
        return answer


_INSTANCE: GraphRAG | None = None


def query(question: str, cfg: AppConfig | None = None) -> str:
    """Answer a question from the persisted GraphRAG index (lazily loaded singleton)."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = GraphRAG.load(cfg)
    return _INSTANCE.query(question)
