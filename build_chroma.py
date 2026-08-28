#!/usr/bin/env python3
"""Build ChromaDB vector store from articles using the local embedding model.

Tunables live in config.yaml (vectordb + embedding sections).

Usage:
    python build_chroma.py             # build with the local SGLang embedder (default)
    python build_chroma.py --dashscope # use the DashScope embedder instead
    python build_chroma.py --rebuild   # delete existing store first
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm

from config import load_config
from parser import ensure_parsed, split_pages


def get_embeddings(emb_cfg, batch_size: int, local: bool = True):
    if local:
        return OpenAIEmbeddings(
            model=emb_cfg.model,
            base_url=emb_cfg.url,
            api_key="dummy",
            check_embedding_ctx_length=False,
            chunk_size=batch_size,
        )
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise EnvironmentError("DASHSCOPE_API_KEY not set")
    return OpenAIEmbeddings(
        model="text-embedding-v4",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=api_key,
        dimensions=emb_cfg.dim,
        check_embedding_ctx_length=False,
        chunk_size=10,  # DashScope max batch size
    )


def load_documents(cfg):
    """Ensure PDFs are parsed, then load per-page Documents (doc_id + page)."""
    md_files = ensure_parsed(cfg.parser.docs_dir, cfg.parser.cache_dir)

    docs = []
    for md_path in md_files:
        doc_id = f"{md_path.stem}.pdf"
        md = md_path.read_text(encoding="utf-8")
        for page_no, page_md in enumerate(split_pages(md, cfg.parser.page_break), start=1):
            if not page_md:
                continue
            docs.append(Document(page_content=page_md,
                                 metadata={"doc_id": doc_id, "page": page_no}))

    print(f"Loaded {len(docs)} page-documents from {len(md_files)} file(s)")
    return docs


def split_documents(docs, chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ". ", " ", ""],  # markdown / multilingual
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def build_vectorstore(chunks, embeddings, chroma_dir: str, collection_name: str, batch_size: int):
    if os.path.exists(chroma_dir):
        import shutil
        shutil.rmtree(chroma_dir)
        print(f"Removed existing {chroma_dir}")

    vs = Chroma(
        embedding_function=embeddings,
        persist_directory=chroma_dir,
        collection_name=collection_name,
    )
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
        vs.add_documents(chunks[i:i + batch_size])

    print(f"Saved {len(chunks)} chunks to {chroma_dir}")
    return vs


def main():
    parser = argparse.ArgumentParser(description="Build ChromaDB from articles")
    parser.add_argument("--dashscope", action="store_true",
                        help="Use the DashScope embedder instead of the local one (default: local)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild (delete existing ChromaDB)")
    args = parser.parse_args()

    cfg = load_config()
    vdb = cfg.vectordb

    local = not args.dashscope
    emb_label = (f"{cfg.embedding.model} @ {cfg.embedding.url}"
                 if local else "text-embedding-v4 @ DashScope")
    print("\nConfig:")
    print(f"  Docs dir   : {cfg.parser.docs_dir}")
    print(f"  Cache dir  : {cfg.parser.cache_dir}")
    print(f"  Chroma dir : {vdb.chroma_dir}")
    print(f"  Collection : {vdb.collection}")
    print(f"  Chunk size : {vdb.chunk_size} (overlap={vdb.chunk_overlap})")
    print(f"  Embedder   : {emb_label}")

    docs = load_documents(cfg)
    if not docs:
        print("No documents found. Aborting.")
        return
    chunks = split_documents(docs, vdb.chunk_size, vdb.chunk_overlap)

    embeddings = get_embeddings(cfg.embedding, vdb.batch_size, local=local)

    print("Testing embedding connection...")
    try:
        test_vec = embeddings.embed_query("清华大学")
        print(f"  Embedding dim: {len(test_vec)}")
    except Exception as e:
        print(f"\nERROR: Could not connect to embedding server at {cfg.embedding.url}")
        print(f"  {e}")
        return

    build_vectorstore(chunks, embeddings, vdb.chroma_dir, vdb.collection, vdb.batch_size)
    print("\nDone! ChromaDB built successfully.")


if __name__ == "__main__":
    main()
