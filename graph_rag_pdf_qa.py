#!/usr/bin/env python3
"""Run GraphRAG over one input PDF and answer one query.

Example:
    python graph_rag_pdf_qa.py --pdf paper.pdf --query "What is GraphRAG?"
    python graph_rag_pdf_qa.py --pdf paper.pdf --query "What is GraphRAG?" --rebuild
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parent


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build/load a GraphRAG index for one PDF and answer a query.",
    )
    parser.add_argument("--pdf", type=Path, required=True, help="Input PDF path")
    parser.add_argument("--query", required=True, help="Question to answer")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="GraphRAG index directory. Default: indexed_db/graphrag_cli/<pdf-stem>",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the PDF-specific GraphRAG index before querying",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=None,
        help="Parse only the first N pages before building the index",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON object with answer, graph path, and index metadata",
    )
    parser.add_argument(
        "--keep-references",
        action="store_true",
        help="Keep the PDF references section instead of stripping it",
    )
    return parser.parse_args(argv)


def default_work_dir(pdf: Path) -> Path:
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", pdf.stem.strip()).strip("._-")
    safe_stem = safe_stem.lower() or "document"
    return Path("indexed_db") / "graphrag_cli" / safe_stem


def config_for_work_dir(cfg, work_dir: Path):
    return replace(cfg, graphrag=replace(cfg.graphrag, working_dir=str(work_dir)))


def _prepare_imports() -> None:
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    load_dotenv(ROOT / ".env")


def _load_pdf_chunks(pdf: Path, cfg, pages: int | None, keep_references: bool):
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from parser import parse_pdf, split_pages, strip_references, to_markdown

    page_range = (1, pages) if pages else None
    doc = parse_pdf(pdf, page_range=page_range)
    markdown = to_markdown(doc)
    if not keep_references and cfg.parser.skip_references:
        markdown = strip_references(markdown)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.graphrag.chunk_size,
        chunk_overlap=cfg.graphrag.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ". ", " ", ""],
    )
    page_docs = [
        Document(page_content=page_md, metadata={"doc_id": pdf.name, "page": page_no})
        for page_no, page_md in enumerate(split_pages(markdown, cfg.parser.page_break), start=1)
        if page_md
    ]
    return splitter.split_documents(page_docs)


def _build_or_load_engine(pdf: Path, cfg, args: argparse.Namespace):
    from graphrag import core
    from graphrag.query import GraphRAG

    work_dir = Path(cfg.graphrag.working_dir)
    graph_file = work_dir / core.GRAPH_FILE
    chroma_dir = work_dir / core.CHROMA_SUBDIR

    if args.rebuild and work_dir.exists():
        shutil.rmtree(work_dir)

    needs_build = not graph_file.exists() or not chroma_dir.exists()
    if needs_build:
        chunks = _load_pdf_chunks(pdf, cfg, args.pages, args.keep_references)
        if not chunks:
            raise RuntimeError(f"No chunks were produced from {pdf}")
        llm = core.build_llm()
        embeddings = core.build_embeddings()
        core.build_and_save(chunks, cfg, llm, embeddings)

    return GraphRAG.load(cfg), needs_build


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    pdf = args.pdf.expanduser().resolve()
    if not pdf.exists():
        raise FileNotFoundError(f"PDF not found: {pdf}")
    if pdf.suffix.lower() != ".pdf":
        raise ValueError(f"Input must be a PDF: {pdf}")

    work_dir = args.work_dir.expanduser().resolve() if args.work_dir else default_work_dir(pdf)

    _prepare_imports()

    from config import load_config
    from graphrag import core

    cfg = config_for_work_dir(load_config(), work_dir)
    rag, built = _build_or_load_engine(pdf, cfg, args)
    answer, path, _content = rag.engine.query(args.query)

    if args.json:
        print(json.dumps({
            "pdf": str(pdf),
            "query": args.query,
            "answer": answer,
            "index_dir": str(Path(cfg.graphrag.working_dir)),
            "built_index": built,
            "graph_nodes_visited": path,
            "graph_file": str(Path(cfg.graphrag.working_dir) / core.GRAPH_FILE),
        }, ensure_ascii=False, indent=2))
    else:
        print(answer)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
