#!/usr/bin/env python3
"""Task 1 — Build KG: extract triples → GraphML (networkx) → visualize.

No database server: the KG is stored as a GraphML file (kg.output_dir/kg.graphml) and
queried in-memory by rag/kg_rag.py.

Usage:
    python build_kg.py                  # full pipeline (parse → extract → graphml → viz)
    python build_kg.py --skip-extract   # reuse existing CSVs (entities/relations)
    python build_kg.py --visualize-only # only regenerate the HTML from the GraphML
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from config import load_config
from kg import graph_store
from kg.graph_store import to_pyvis


def main():
    import argparse
    cfg = load_config()
    out_dir = Path(cfg.kg.output_dir)

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path(cfg.parser.cache_dir))
    parser.add_argument("--cache-dir", type=Path, default=out_dir / "cache")
    parser.add_argument("--viz-output", type=Path, default=out_dir / "kg_viz.html")
    parser.add_argument("--viz-limit", type=int, default=cfg.kg.viz_limit)
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--visualize-only", action="store_true")
    args = parser.parse_args()

    entities_csv = out_dir / "entities.csv"
    relations_csv = out_dir / "relations.csv"

    # --visualize-only: just regenerate the HTML from the stored graph
    if args.visualize_only:
        to_pyvis(graph_store.load(cfg), args.viz_limit, args.viz_output)
        return

    # Extract → CSV
    if not args.skip_extract:
        from parser import ensure_parsed
        ensure_parsed(cfg.parser.docs_dir, cfg.parser.cache_dir)
        from kg.extract_kg import main as ex
        sys.argv = [
            "extract_kg",
            "--input-dir",  str(args.input_dir),
            "--output-dir", str(out_dir),
            "--cache-dir",  str(args.cache_dir),
            "--base-url",   cfg.llm.base_url,
            "--model",      cfg.llm.model,
            "--workers",    str(cfg.workers),
        ]
        try:
            ex()
        except SystemExit:
            pass
    elif not entities_csv.exists():
        print("[ERROR] --skip-extract requires existing CSV files.")
        sys.exit(1)

    # Build + persist GraphML
    graph = graph_store.build_from_csv(entities_csv, relations_csv)
    graph_store.save(graph, graph_store.graphml_path(cfg))
    print(f"KG saved → {graph_store.graphml_path(cfg)} "
          f"({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges)")

    # Visualize
    to_pyvis(graph, args.viz_limit, args.viz_output)


if __name__ == "__main__":
    main()
