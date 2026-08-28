from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

import yaml


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str
    user: str
    password: str
    database: str
    use_apoc: bool


@dataclass(frozen=True)
class EmbeddingConfig:
    url: str
    model: str
    dim: int


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str


@dataclass(frozen=True)
class VectorDBConfig:
    chroma_dir: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    batch_size: int


@dataclass(frozen=True)
class KGConfig:
    output_dir: str
    chunk_size: int
    chunk_overlap: int
    temperature: float
    viz_limit: int


@dataclass(frozen=True)
class ParserConfig:
    docs_dir: str
    cache_dir: str
    page_break: str
    vlm_url: str
    vlm_model: str
    prompt: str
    picture_area_threshold: float
    do_ocr: bool
    skip_references: bool


@dataclass(frozen=True)
class RerankConfig:
    enabled: bool
    url: str
    model: str
    top_n: int
    top_k: int


@dataclass(frozen=True)
class GraphRAGConfig:
    working_dir: str
    chunk_size: int
    chunk_overlap: int
    edges_threshold: float
    retrieve_k: int
    alpha: float
    beta: float
    max_context_length: int


@dataclass(frozen=True)
class AppConfig:
    neo4j: Neo4jConfig
    embedding: EmbeddingConfig
    llm: LLMConfig
    workers: int
    vectordb: VectorDBConfig
    kg: KGConfig
    parser: ParserConfig
    rerank: RerankConfig
    graphrag: GraphRAGConfig


CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> AppConfig:
    """Load tunables from config.yaml; inject secrets (NEO4J_PASSWORD) from env."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))

    n = data["neo4j"]
    neo4j = Neo4jConfig(
        uri=n["uri"],
        user=n["user"],
        password=os.getenv("NEO4J_PASSWORD", "changeme"),
        database=n["database"],
        use_apoc=bool(n["use_apoc"]),
    )
    e = data["embedding"]
    embedding = EmbeddingConfig(url=e["url"], model=e["model"], dim=int(e["dim"]))
    l = data["llm"]
    llm = LLMConfig(base_url=l["base_url"], model=l["model"])
    v = data["vectordb"]
    vectordb = VectorDBConfig(
        chroma_dir=v["chroma_dir"], collection=v["collection"],
        chunk_size=int(v["chunk_size"]), chunk_overlap=int(v["chunk_overlap"]),
        batch_size=int(v["batch_size"]),
    )
    k = data["kg"]
    kg = KGConfig(
        output_dir=k["output_dir"],
        chunk_size=int(k["chunk_size"]), chunk_overlap=int(k["chunk_overlap"]),
        temperature=float(k["temperature"]), viz_limit=int(k["viz_limit"]),
    )
    p = data["parser"]
    parser = ParserConfig(
        docs_dir=p["docs_dir"], cache_dir=p["cache_dir"], page_break=p["page_break"],
        vlm_url=p["vlm_url"], vlm_model=p["vlm_model"], prompt=p["prompt"],
        picture_area_threshold=float(p["picture_area_threshold"]),
        do_ocr=bool(p["do_ocr"]),
        skip_references=bool(p.get("skip_references", True)),
    )
    rr = data["rerank"]
    rerank = RerankConfig(
        enabled=bool(rr["enabled"]), url=rr["url"], model=rr["model"],
        top_n=int(rr["top_n"]), top_k=int(rr["top_k"]),
    )
    g = data["graphrag"]
    graphrag = GraphRAGConfig(
        working_dir=g["working_dir"],
        chunk_size=int(g["chunk_size"]), chunk_overlap=int(g["chunk_overlap"]),
        edges_threshold=float(g["edges_threshold"]), retrieve_k=int(g["retrieve_k"]),
        alpha=float(g["alpha"]), beta=float(g["beta"]),
        max_context_length=int(g["max_context_length"]),
    )
    return AppConfig(
        neo4j=neo4j, embedding=embedding, llm=llm, workers=int(data.get("workers", 4)),
        vectordb=vectordb, kg=kg, parser=parser, rerank=rerank, graphrag=graphrag,
    )
