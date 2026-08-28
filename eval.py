#!/usr/bin/env python3
"""Evaluate baseline RAG, KG+RAG, and GraphRAG against eval_dataset/qa.json.

Scoring: English LLM-as-judge, 3-level (correct/partial/incorrect -> 1.0/0.5/0.0).
The judge also emits a 1-5 user-quality rating and a hallucination flag (yes/no),
aggregated into per-system mean_rating and hallucination_rate.
Gold "Not answerable" is correct only if the model abstains.

Usage:
    python eval.py                          # all systems, local LLM (config.yaml)
    python eval.py --max-questions 3        # quick subset
    python eval.py --systems baseline,graphrag   # only these (skip kg_rag)
    python eval.py --dashscope              # use the DashScope API instead
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from config import load_config
from rerank import rerank
from tqdm import tqdm

_CFG = load_config()
_DASHSCOPE = False  # set in main()


# ── Model builders ──────────────────────────────────────────────────────────

def _make_llm(max_tokens: int = 256):
    from langchain_openai import ChatOpenAI
    if _DASHSCOPE:
        return ChatOpenAI(model="qwen3.5-flash",
                          base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                          api_key=os.getenv("DASHSCOPE_API_KEY"),
                          temperature=0, max_tokens=max_tokens, timeout=60,
                          extra_body={"enable_thinking": False})
    return ChatOpenAI(model=_CFG.llm.model, base_url=_CFG.llm.base_url, api_key="dummy",
                      temperature=0, max_tokens=max_tokens, timeout=60,
                      extra_body={"chat_template_kwargs": {"enable_thinking": False}})


def _make_embeddings():
    from langchain_openai import OpenAIEmbeddings
    if _DASHSCOPE:
        return OpenAIEmbeddings(model="text-embedding-v4",
                                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                                api_key=os.getenv("DASHSCOPE_API_KEY"),
                                dimensions=_CFG.embedding.dim,
                                check_embedding_ctx_length=False, chunk_size=10)
    return OpenAIEmbeddings(model=_CFG.embedding.model, base_url=_CFG.embedding.url,
                            api_key="dummy", check_embedding_ctx_length=False)


# ── Data ────────────────────────────────────────────────────────────────────

def load_questions(path: str) -> list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _mean(xs: list) -> float:
    return float(np.mean(xs)) if xs else 0.0


# ── Baseline vector RAG ─────────────────────────────────────────────────────

_retriever = None

def _get_retriever():
    global _retriever
    if _retriever is None:
        from langchain_chroma import Chroma
        _retriever = Chroma(persist_directory=_CFG.vectordb.chroma_dir,
                            collection_name=_CFG.vectordb.collection,
                            embedding_function=_make_embeddings()
                            ).as_retriever(search_kwargs={"k": _CFG.rerank.top_n})
    return _retriever


def run_baseline(question: str) -> dict:
    t0 = time.time()
    try:
        docs = _get_retriever().invoke(question)
        passages = rerank(question, [d.page_content for d in docs], _CFG.rerank.top_k)
        context = "\n\n".join(passages)
        ans = _make_llm().invoke([
            {"role": "system", "content": "You answer questions using only the provided "
             "context. If the context is insufficient, say you cannot answer. Be concise."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"},
        ]).content
        return {"answer": ans, "latency_ms": (time.time() - t0) * 1000}
    except Exception as e:
        return {"answer": f"[ERROR] {e}", "latency_ms": (time.time() - t0) * 1000, "error": str(e)}


# ── KG+RAG ──────────────────────────────────────────────────────────────────

_pipe = None

def _get_pipe():
    global _pipe
    if _pipe is None:
        import rag.kg_rag as kg
        kg._build_llm = lambda base_url, model, streaming=False: _make_llm()
        _pipe = kg.build_pipeline(chroma_dir=_CFG.vectordb.chroma_dir)
    return _pipe


def run_kg_rag(question: str, strategy: str, kg_weight: float) -> dict:
    t0 = time.time()
    try:
        pipe = _get_pipe()
        pipe.fusion, pipe.kg_weight = strategy, kg_weight
        r = pipe.ask_sync(question)
        return {"answer": r.answer, "kg_entities": len(r.linked_entities),
                "kg_edges": len(r.subgraph_rels), "confidence": r.confidence,
                "latency_ms": r.latency_ms}
    except Exception as e:
        return {"answer": f"[ERROR] {e}", "kg_entities": 0, "kg_edges": 0,
                "confidence": 0.0, "latency_ms": (time.time() - t0) * 1000, "error": str(e)}


# ── GraphRAG (chunk-similarity graph + traversal) ────────────────────────────

def run_graphrag(question: str) -> dict:
    t0 = time.time()
    try:
        import graphrag.query as gq  # lazy: importing eval needs no index/server
        ans = gq.query(question)
        return {"answer": ans, "latency_ms": (time.time() - t0) * 1000}
    except Exception as e:
        return {"answer": f"[ERROR] {e}", "latency_ms": (time.time() - t0) * 1000, "error": str(e)}


# ── LLM-as-judge (English, 3-level) ─────────────────────────────────────────

_VERDICT = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

def _parse_judge(raw: str) -> dict:
    m = re.search(r"verdict:\s*(correct|partial|incorrect)", raw, re.I)
    label = m.group(1).lower() if m else "incorrect"
    rt = re.search(r"rating:\s*([1-5])", raw)
    rating = int(rt.group(1)) if rt else 3  # neutral default if unparseable
    hl = re.search(r"hallucination:\s*(yes|no)", raw, re.I)
    hallucinated = bool(hl) and hl.group(1).lower() == "yes"
    rm = re.search(r"reason:\s*(.+)", raw, re.I)
    return {"score": _VERDICT.get(label, 0.0), "label": label,
            "rating": rating, "hallucinated": hallucinated,
            "reason": rm.group(1).strip() if rm else ""}


def judge(question: str, gold: str, answer_format: str, answer: str) -> dict:
    prompt = (
        "You are grading a question-answering system against a gold answer.\n"
        f"Question: {question}\n"
        f"Gold answer: {gold}   (answer format: {answer_format})\n"
        f"Model answer: {answer}\n\n"
        "Compare the key facts. If the gold answer is \"Not answerable\", the model is "
        "correct only if it declines or says it cannot answer; a fabricated specific "
        "answer is incorrect. Otherwise judge whether the model's answer matches the "
        "gold facts.\n\n"
        "Also report:\n"
        "- rating: an integer 1-5 for overall answer quality from a user's perspective "
        "(5 = fully correct, clear and helpful; 3 = partially useful; 1 = wrong or useless).\n"
        "- hallucination: 'yes' if the answer asserts facts unsupported by or "
        "contradicting the gold answer (including fabricating a specific answer when the "
        "gold is \"Not answerable\"); otherwise 'no'.\n\n"
        "Reply with exactly four lines:\n"
        "verdict: correct | partial | incorrect\n"
        "rating: <1-5>\n"
        "hallucination: yes | no\n"
        "reason: <max 15 words>"
    )
    try:
        raw = _make_llm().invoke([{"role": "user", "content": prompt}]).content
        return _parse_judge(raw)
    except Exception as e:
        return {"score": 0.0, "label": "incorrect", "rating": 1,
                "hallucinated": False, "reason": f"judge error: {e}"}


def _by_format(rows: list) -> dict:
    buckets: dict[str, list] = {}
    for r in rows:
        buckets.setdefault(r["answer_format"], []).append(r["score"])
    return {fmt: {"count": len(s), "mean_score": round(_mean(s), 4)} for fmt, s in buckets.items()}


# ── Main ────────────────────────────────────────────────────────────────────

ALL_SYSTEMS = ["baseline", "kg_rag", "graphrag"]
_LABEL = {"baseline": "Baseline", "kg_rag": "KG+RAG", "graphrag": "GraphRAG"}


def _imp_key(system: str) -> str:
    return "improvement_kg" if system == "kg_rag" else f"improvement_{system}"


def _prewarm(systems: list) -> None:
    """Build the per-system shared singletons once, before the thread pool, so
    concurrent workers don't race on lazy initialization (retriever / kg pipeline /
    graphrag index load)."""
    if "baseline" in systems:
        _get_retriever()
    if "kg_rag" in systems:
        _get_pipe()
    if "graphrag" in systems:
        import graphrag.query as gq
        gq._INSTANCE = gq.GraphRAG.load()


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate baseline RAG + KG+RAG + GraphRAG on qa.json")
    ap.add_argument("--questions", default="eval_dataset/qa.json")
    ap.add_argument("--output-dir", default="eval_results")
    ap.add_argument("--max-questions", type=int, default=0)
    ap.add_argument("--systems", default=",".join(ALL_SYSTEMS),
                    help=f"Comma-separated subset of systems to run (choices: {', '.join(ALL_SYSTEMS)})")
    ap.add_argument("--workers", type=int, default=_CFG.workers,
                    help="Questions evaluated concurrently (the local server batches them); "
                         "defaults to workers in config.yaml. 1 = sequential")
    ap.add_argument("--strategy", default="weighted_fusion",
                    choices=["weighted_fusion", "sequential_fuse", "interleaved_fuse"])
    ap.add_argument("--kg-weight", type=float, default=0.5)
    ap.add_argument("--dashscope", action="store_true",
                    help="Use the DashScope API instead of the local LLM")
    args = ap.parse_args()

    requested = {s.strip() for s in args.systems.split(",") if s.strip()}
    unknown = requested - set(ALL_SYSTEMS)
    if unknown:
        ap.error(f"unknown system(s): {sorted(unknown)}; choose from {ALL_SYSTEMS}")
    systems = [s for s in ALL_SYSTEMS if s in requested]  # canonical order

    global _DASHSCOPE
    _DASHSCOPE = args.dashscope

    def run_system(name: str, text: str) -> dict:
        if name == "baseline":
            return run_baseline(text)
        if name == "kg_rag":
            return run_kg_rag(text, args.strategy, args.kg_weight)
        return run_graphrag(text)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    questions = load_questions(args.questions)
    if args.max_questions > 0:
        questions = questions[:args.max_questions]
    workers = max(1, args.workers)
    print(f"\nLoaded {len(questions)} questions | systems={','.join(systems)} | "
          f"strategy={args.strategy} | kg_weight={args.kg_weight} | workers={workers}")

    def eval_question(i: int, q: dict) -> dict:
        text = q["question"]
        gold = str(q["answer"])
        fmt = q["answer_format"]
        entry = {"id": i, "doc_id": q.get("doc_id"), "question": text,
                 "gold": gold, "answer_format": fmt}
        for s in systems:
            out = run_system(s, text)
            verdict = judge(text, gold, fmt, out["answer"])
            row = {"id": i, "answer_format": fmt, "answer": out["answer"],
                   "latency_ms": out["latency_ms"], **verdict}
            if s == "kg_rag":
                row["kg_entities"] = out.get("kg_entities", 0)
                row["kg_edges"] = out.get("kg_edges", 0)
                row["confidence"] = out.get("confidence", 0.0)
            entry[s] = row
        return entry

    # Initialize shared singletons once, then evaluate questions concurrently
    # (the local server batches the in-flight requests). Order is preserved by index.
    _prewarm(systems)
    all_results: list = [None] * len(questions)
    if workers == 1:
        for i, q in enumerate(tqdm(questions, desc="Evaluating")):
            all_results[i] = eval_question(i, q)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(eval_question, i, q): i for i, q in enumerate(questions)}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Evaluating"):
                all_results[futs[fut]] = fut.result()

    rows = {s: [entry[s] for entry in all_results] for s in systems}

    def _abstain_acc(system_rows):
        ans = [r["score"] for r, q in zip(system_rows, questions) if str(q["answer"]).strip().lower() != "not answerable"]
        nans = [r["score"] for r, q in zip(system_rows, questions) if str(q["answer"]).strip().lower() == "not answerable"]
        return {"answerable": round(_mean(ans), 4), "not_answerable": round(_mean(nans), 4)}

    summary = {}
    for s in systems:
        scores = [r["score"] for r in rows[s]]
        block = {"mean_accuracy": round(_mean(scores), 4),
                 "mean_rating": round(_mean([r["rating"] for r in rows[s]]), 3),
                 "hallucination_rate": round(
                     _mean([1.0 if r["hallucinated"] else 0.0 for r in rows[s]]), 4),
                 "mean_latency_ms": round(_mean([r["latency_ms"] for r in rows[s]]), 2),
                 "by_format": _by_format(rows[s]), **_abstain_acc(rows[s])}
        if s == "kg_rag":
            block["mean_kg_entities"] = round(_mean([r["kg_entities"] for r in rows[s]]), 2)
            block["mean_kg_edges"] = round(_mean([r["kg_edges"] for r in rows[s]]), 2)
            confs = [r.get("confidence", 0.0) for r in rows[s]]
            block["mean_confidence"] = round(_mean(confs), 3)
            # Calibration: does confidence track correctness?
            block["confidence_when_correct"] = round(
                _mean([r.get("confidence", 0.0) for r in rows[s] if r["score"] == 1.0]), 3)
            block["confidence_when_incorrect"] = round(
                _mean([r.get("confidence", 0.0) for r in rows[s] if r["score"] == 0.0]), 3)
        summary[s] = block
    if "baseline" in systems:
        b_scores = [r["score"] for r in rows["baseline"]]
        for s in systems:
            if s != "baseline":
                summary[_imp_key(s)] = round(_mean([r["score"] for r in rows[s]]) - _mean(b_scores), 4)

    ts = time.strftime("%Y%m%d_%H%M%S")
    (output_dir / f"results_{ts}.json").write_text(
        json.dumps({"summary": summary, "questions": all_results}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    with (output_dir / f"results_{ts}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["id", "answer_format", "gold"]
        for s in systems:
            header += [f"{s}_answer", f"{s}_score", f"{s}_rating", f"{s}_halluc"]
            if s == "kg_rag":
                header += ["kg_entities", "kg_edges", "kg_confidence"]
        if "baseline" in systems:
            header += [_imp_key(s) for s in systems if s != "baseline"]
        w.writerow(header)
        for r in all_results:
            row = [r["id"], r["answer_format"], r["gold"]]
            for s in systems:
                row += [r[s]["answer"], r[s]["score"], r[s]["rating"], int(r[s]["hallucinated"])]
                if s == "kg_rag":
                    row += [r[s]["kg_entities"], r[s]["kg_edges"], r[s].get("confidence", 0.0)]
            if "baseline" in systems:
                row += [round(r[s]["score"] - r["baseline"]["score"], 2)
                        for s in systems if s != "baseline"]
            w.writerow(row)

    print(f"\n{'='*60}")
    for s in systems:
        print(f"  {_LABEL[s]:9s} Acc={summary[s]['mean_accuracy']:.3f}  "
              f"Rating={summary[s]['mean_rating']:.2f}/5  "
              f"Halluc={summary[s]['hallucination_rate']:.0%}  "
              f"Latency={summary[s]['mean_latency_ms']:.0f}ms")
    if "baseline" in systems and len(systems) > 1:
        imp = "   ".join(f"{_LABEL[s]}: {summary[_imp_key(s)]:+.3f}"
                         for s in systems if s != "baseline")
        print(f"  Improvement vs baseline -> {imp}")
    print(f"  Results -> {output_dir}/results_{ts}.json / .csv")
    print("="*60)


if __name__ == "__main__":
    main()
