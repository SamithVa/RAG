#!/usr/bin/env python3
"""Build the GraphRAG index: parse PDFs -> chunk -> concept graph -> persist.

Reads the same parsed-markdown cache as build_chroma.py / build_kg.py, builds a
chunk-similarity graph (graphrag/core.py), and persists the graph + a Chroma
vector store under graphrag.working_dir.

Usage:
    python build_graphrag.py             # build the index
    python build_graphrag.py --rebuild   # delete the working dir first
    python build_graphrag.py --viz       # also write graphrag_viz.html
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import load_config
from parser import ensure_parsed, split_pages
from graphrag import core


def load_chunks(cfg) -> list[Document]:
    """Parse PDFs (idempotent) and split the markdown cache into chunks."""
    md_files = ensure_parsed(cfg.parser.docs_dir, cfg.parser.cache_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.graphrag.chunk_size,
        chunk_overlap=cfg.graphrag.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ". ", " ", ""],
    )
    docs = []
    for md_path in md_files:
        doc_id = f"{md_path.stem}.pdf"
        md = md_path.read_text(encoding="utf-8")
        for page_no, page_md in enumerate(split_pages(md, cfg.parser.page_break), start=1):
            if not page_md:
                continue
            docs.append(Document(page_content=page_md,
                                 metadata={"doc_id": doc_id, "page": page_no}))
    chunks = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} page-documents from {len(md_files)} file(s) -> {len(chunks)} chunks")
    return chunks


def main():
    ap = argparse.ArgumentParser(description="Build the GraphRAG index")
    ap.add_argument("--rebuild", action="store_true", help="Delete the working dir first")
    ap.add_argument("--viz", action="store_true", help="Also write graphrag_viz.html")
    args = ap.parse_args()

    cfg = load_config()
    wd = Path(cfg.graphrag.working_dir)

    print("\nConfig:")
    print(f"  Docs dir    : {cfg.parser.docs_dir}")
    print(f"  Working dir : {wd}")
    print(f"  Chunk size  : {cfg.graphrag.chunk_size} (overlap={cfg.graphrag.chunk_overlap})")
    print(f"  Edge thresh : {cfg.graphrag.edges_threshold}")
    print(f"  LLM         : {cfg.llm.model} @ {cfg.llm.base_url}")
    print(f"  Embedder    : {cfg.embedding.model} @ {cfg.embedding.url}")

    if args.rebuild and wd.exists():
        shutil.rmtree(wd)
        print(f"Removed existing {wd}")

    chunks = load_chunks(cfg)
    if not chunks:
        print("No documents found. Aborting.")
        return

    llm = core.build_llm()
    embeddings = core.build_embeddings()

    print("Testing embedding connection...")
    try:
        dim = len(embeddings.embed_query("test"))
        print(f"  Embedding dim: {dim}")
    except Exception as e:
        print(f"\nERROR: Could not connect to embedding server at {cfg.embedding.url}\n  {e}")
        return

    graph, _ = core.build_and_save(chunks, cfg, llm, embeddings)
    print(f"\nGraph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print(f"Saved to {wd}")

    if args.viz:
        out = core.visualize(graph, wd / "graphrag_viz.html")
        print(f"Visualization saved -> {out}")

    print("\nDone! GraphRAG index built successfully.")


if __name__ == "__main__":
    main()
