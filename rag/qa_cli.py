"""
Task 2 — Interactive KG+RAG QA CLI
=================================
Provides an interactive question-answering interface powered by KG+RAG.

Usage:
    python rag/qa_cli.py                    # interactive mode
    python rag/qa_cli.py "清华大学是哪一年成立的？"  # single question
    python rag/qa_cli.py --strategy weighted_fusion --kg-weight 0.7
    python rag/qa_cli.py --no-stream         # disable streaming
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from rag.kg_rag import build_pipeline, KGRAGResult
from confidence import confidence_label
from feedback import record_feedback, summarize_feedback

# Runtime human-feedback log (subsystem 3).
FEEDBACK_PATH = ROOT / "eval_results" / "feedback.jsonl"


# ── Output helpers ─────────────────────────────────────────────────────────

def _print_sep(char: str = "=", length: int = 70) -> None:
    print(char * length)


def _print_result(result: KGRAGResult, verbose: bool = False) -> None:
    _print_sep()
    print(f"问题: {result.question}")
    _print_sep("-")
    print("回答:")
    print(result.answer)
    print(f"\n置信度: {result.confidence:.2f} ({confidence_label(result.confidence)})")
    _print_sep("-")

    if verbose:
        print(f"融合策略 : {result.fusion_strategy}")
        print(f"耗时     : {result.latency_ms:.0f} ms")
        print(f"关联实体 : {len(result.linked_entities)} 个")
        print(f"子图节点 : {len(result.subgraph_nodes)} 个")
        print(f"子图边   : {len(result.subgraph_rels)} 条")

        if result.kg_evidence:
            print("\n【知识图谱检索结果】")
            for ev in result.kg_evidence:
                print(f"  {ev}")
        else:
            print("\n【知识图谱检索结果】  (无)")

        if result.text_chunks:
            print("\n【文本检索结果 Top-5】")
            for i, chunk in enumerate(result.text_chunks, 1):
                print(f"  [{i}] {chunk[:120]}...")
        else:
            print("\n【文本检索结果】  (无)")

    _print_sep()


# ── Human feedback (subsystem 3) ──────────────────────────────────────────────

def _collect_feedback(result: KGRAGResult, path=FEEDBACK_PATH) -> None:
    """Ask the user to rate the answer and log the preference."""
    try:
        raw = input("这个回答有帮助吗？[y=👍 / n=👎 / 回车跳过]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    vote = {"y": "up", "yes": "up", "n": "down", "no": "down"}.get(raw)
    if not vote:
        return
    record_feedback(path, {
        "question": result.question,
        "answer": result.answer,
        "confidence": result.confidence,
        "fusion_strategy": result.fusion_strategy,
        "vote": vote,
    })
    print(f"  ✓ 已记录反馈 ({'👍' if vote == 'up' else '👎'})，谢谢！")


def _print_feedback_stats(path=FEEDBACK_PATH) -> None:
    s = summarize_feedback(path)
    print(f"反馈统计: 共 {s['total']} 条 | 👍 {s['up']}  👎 {s['down']} | "
          f"好评率 {s['up_rate']:.0%}")


# ── Interactive loop ─────────────────────────────────────────────────────────

def interactive_mode(pipeline, no_stream: bool = False, feedback: bool = True) -> None:
    print("╔══════════════════════════════════════════════╗")
    print("║   学术问答 KG+RAG 系统                         ║")
    print("║   输入 quit 退出 · stats 查看反馈统计          ║")
    print("╚══════════════════════════════════════════════╝\n")
    while True:
        try:
            q = input("请输入问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if q.lower() in ("quit", "exit", "q"):
            print("再见！")
            break
        if q.lower() == "stats":
            _print_feedback_stats()
            continue
        if not q:
            continue
        print()
        try:
            result = pipeline.ask(q, streaming=not no_stream)
            _print_result(result, verbose=True)
            if feedback:
                _collect_feedback(result)
        except Exception as e:
            print(f"[错误] {e}")
            import traceback
            traceback.print_exc()


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="KG+RAG 交互式问答系统")
    parser.add_argument("question", nargs="?", help="单次提问（省略则进入交互模式）")
    parser.add_argument("--strategy",   default=os.getenv("FUSION_STRATEGY", "weighted_fusion"),
                        choices=["weighted_fusion", "sequential_fuse", "interleaved_fuse"],
                        help="融合策略")
    parser.add_argument("--kg-weight",  type=float, default=float(os.getenv("KG_WEIGHT", "0.5")),
                        help="KG权重 0.0–1.0 (仅 weighted_fusion)")
    parser.add_argument("--no-stream",  action="store_true", help="禁用流式输出")
    parser.add_argument("--chroma-dir", default=None,
                        help="ChromaDB dir (default: config.yaml vectordb.chroma_dir)")
    parser.add_argument("--top-k",      type=int, default=5, help="KG top-k entities")
    parser.add_argument("--depth",      type=int, default=2, help="子图扩展深度")
    parser.add_argument("--verbose",    action="store_true", help="显示检索细节")
    parser.add_argument("--no-feedback", action="store_true", help="禁用 👍/👎 人工反馈采集")
    args = parser.parse_args()

    pipeline = build_pipeline(chroma_dir=args.chroma_dir, verbose=args.verbose)
    pipeline.fusion = args.strategy
    pipeline.kg_weight = args.kg_weight
    pipeline.text_top_k = args.top_k
    pipeline.kg_top_k = args.top_k
    pipeline.depth = args.depth

    if args.question:
        result = pipeline.ask(args.question, streaming=not args.no_stream)
        _print_result(result, verbose=args.verbose)
        # Only solicit feedback when attached to a terminal (not piped/scripted).
        if not args.no_feedback and sys.stdin.isatty():
            _collect_feedback(result)
    else:
        interactive_mode(pipeline, no_stream=args.no_stream, feedback=not args.no_feedback)

    pipeline.close()


if __name__ == "__main__":
    main()
