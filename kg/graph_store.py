"""File-based KG: build a networkx graph from the extracted CSVs, persist as GraphML.

Replaces Neo4j. The KG (typed entities + relations) is small, so it loads once into
an in-memory MultiDiGraph and is queried directly — no database server needed.

This module also holds the CSV row loaders (formerly ``kg/import_csv.py``) and the
pyvis HTML visualization (formerly ``kg/visualize_kg.py``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx
import pandas as pd

from config import AppConfig


# ── CSV row loaders ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EntityRow:
    id: str
    name: str
    type: str
    properties: Dict[str, Any]


@dataclass(frozen=True)
class RelationRow:
    source_id: str
    target_id: str
    type: str
    properties: Dict[str, Any]


def _parse_properties(value: Any) -> Dict[str, Any]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {"raw": value}
    return {}


def load_entities(path: str) -> List[EntityRow]:
    df = pd.read_csv(path)
    rows: List[EntityRow] = []
    for _, row in df.iterrows():
        rows.append(
            EntityRow(
                id=str(row["id"]),
                name=str(row["name"]),
                type=str(row.get("type", "Entity")),
                properties=_parse_properties(row.get("properties")),
            )
        )
    return rows


def load_relations(path: str) -> List[RelationRow]:
    df = pd.read_csv(path)
    rows: List[RelationRow] = []
    for _, row in df.iterrows():
        rows.append(
            RelationRow(
                source_id=str(row["source_id"]),
                target_id=str(row["target_id"]),
                type=str(row.get("type", "RELATED_TO")),
                properties=_parse_properties(row.get("properties")),
            )
        )
    return rows


# ── GraphML store ─────────────────────────────────────────────────────────────

def graphml_path(cfg: AppConfig) -> Path:
    return Path(cfg.kg.output_dir) / "kg.graphml"


def build_from_csv(entities_csv, relations_csv) -> nx.MultiDiGraph:
    """Typed graph: nodes carry name/type/description, edges carry type/description."""
    g = nx.MultiDiGraph()
    for e in load_entities(str(entities_csv)):
        g.add_node(e.id, name=e.name, type=e.type,
                   description=str(e.properties.get("description", "")))
    for r in load_relations(str(relations_csv)):
        g.add_edge(r.source_id, r.target_id, type=r.type,
                   description=str(r.properties.get("description", "")))
    return g


def save(graph: nx.MultiDiGraph, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, str(path))


def load(cfg: AppConfig) -> nx.MultiDiGraph:
    """Load the persisted GraphML; if absent, build it from the CSVs."""
    path = graphml_path(cfg)
    if path.exists():
        return nx.read_graphml(str(path), force_multigraph=True)
    out = Path(cfg.kg.output_dir)
    return build_from_csv(out / "entities.csv", out / "relations.csv")


# ── Visualization ─────────────────────────────────────────────────────────────

def to_pyvis(graph: nx.MultiDiGraph, limit: int, output) -> None:
    """Render up to `limit` edges of the KG to an interactive HTML file."""
    from pyvis.network import Network  # lazy: only needed when visualizing

    viz = nx.MultiDiGraph()
    for u, v, data in list(graph.edges(data=True))[:limit]:
        viz.add_node(u, label=graph.nodes[u].get("name", u), group=graph.nodes[u].get("type", ""))
        viz.add_node(v, label=graph.nodes[v].get("name", v), group=graph.nodes[v].get("type", ""))
        viz.add_edge(u, v, label=data.get("type", ""))
    net = Network(height="750px", width="100%", directed=True)
    net.from_nx(viz)
    net.save_graph(str(output))
    print(f"Saved → {output} ({viz.number_of_nodes()} nodes, {viz.number_of_edges()} edges)")
