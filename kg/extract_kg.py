"""
Extract entities and relations from document text using an OpenAI-compatible LLM.

Usage:
    python -m kg.extract_kg --input-dir indexed_db/parsed --output-dir indexed_db/kg_db/output
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

SYSTEM_PROMPT = """You are a knowledge-graph extraction expert. Extract entities and relations from the text and output compact JSON only (no whitespace or newlines, no other text).

Entity type t must be one of: Person/Organization/Method/Model/Dataset/Task/Metric/Concept
Relation p must be one of: proposes|uses|evaluates_on|outperforms|part_of|authored_by|trained_on|based_on|achieves|applied_to|compared_with

Output format:
{"e":[{"n":"name","t":"type"}],"r":[{"s":"source_name","o":"target_name","p":"relation"}]}

Rules:
1. Normalize entity names (e.g., use "GPT-4", not "the GPT-4 model").
2. s and o must be names that exist in e.
"""

USER_TEMPLATE = """Text:
{text}

Output compact JSON:"""


from config import load_config

_CFG = load_config()
CHUNK_SIZE = _CFG.kg.chunk_size
CHUNK_OVERLAP = _CFG.kg.chunk_overlap
MAX_NEW_TOKENS = 8192

# Entity/relation vocabularies — mirror SYSTEM_PROMPT. Used as enum constraints
# in the JSON schema so the local model can only emit valid types/relations.
_ENTITY_TYPES = ["Person", "Organization", "Method", "Model", "Dataset", "Task", "Metric", "Concept"]
_RELATIONS = ["proposes", "uses", "evaluates_on", "outperforms", "part_of",
              "authored_by", "trained_on", "based_on", "achieves", "applied_to", "compared_with"]

# JSON schema for constrained (guided) decoding — forces the exact compact shape
# with string values, preventing off-schema/truncated output from small models.
KG_SCHEMA = {
    "type": "object",
    "properties": {
        "e": {"type": "array", "items": {
            "type": "object",
            "properties": {"n": {"type": "string"}, "t": {"type": "string", "enum": _ENTITY_TYPES}},
            "required": ["n", "t"], "additionalProperties": False,
        }},
        "r": {"type": "array", "items": {
            "type": "object",
            "properties": {"s": {"type": "string"}, "o": {"type": "string"},
                           "p": {"type": "string", "enum": _RELATIONS}},
            "required": ["s", "o", "p"], "additionalProperties": False,
        }},
    },
    "required": ["e", "r"], "additionalProperties": False,
}


def build_local_client(base_url: str, model: str) -> OpenAI:
    client = OpenAI(base_url=base_url, api_key="none")
    client.model = model
    client.is_local = True
    return client


def build_dashscope_client(model: str = "qwen3-max") -> OpenAI:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise EnvironmentError("DASHSCOPE_API_KEY environment variable is not set")
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    client.model = model
    client.is_local = False
    return client


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks on paragraph/sentence boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    for sep in (r"\n\n+", r"\n", r"(?<=[。！？；])"):
        parts = [p.strip() for p in re.split(sep, text) if p.strip()]
        if len(parts) > 1:
            break
    else:
        parts = [text]

    if len(parts) == 1 and len(parts[0]) > chunk_size:
        s = parts[0]
        parts = [s[i:i + chunk_size] for i in range(0, len(s), chunk_size - overlap)]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for part in parts:
        part_len = len(part)
        if current and current_len + part_len + 1 > chunk_size:
            chunks.append(" ".join(current))
            carry: list[str] = []
            carry_len = 0
            for p in reversed(current):
                if carry_len + len(p) + 1 <= overlap:
                    carry.insert(0, p)
                    carry_len += len(p) + 1
                else:
                    break
            current = carry + [part]
            current_len = carry_len + part_len
        else:
            current.append(part)
            current_len += part_len + 1

    if current:
        chunks.append(" ".join(current))

    return chunks


def _call_llm(client: OpenAI, text_chunk: str, max_new_tokens: int = MAX_NEW_TOKENS) -> dict[str, Any]:
    # print(f"  Calling LLM on chunk (len={len(text_chunk)}) ...")
    response = client.chat.completions.create(
        model=client.model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(text=text_chunk)},
        ],
        max_tokens=max_new_tokens,
        temperature=_CFG.kg.temperature,
        response_format=(
            {"type": "json_schema", "json_schema": {"name": "kg", "schema": KG_SCHEMA}}
            if getattr(client, "is_local", False)
            else {"type": "json_object"}
        ),
        extra_body=(
            {
                "chat_template_kwargs": {"enable_thinking": False},
                "repetition_penalty": 1.15,
            }
            if getattr(client, "is_local", False)
            else {"enable_thinking": False}
        ),
    )
    raw = response.choices[0].message.content or ""
    # print(f'Response len = {len(raw)}')
    return _parse_json(raw.strip())


def _extract_braced(s: str, start: int) -> tuple[str, int]:
    """Extract the outermost JSON object/array starting at `start`."""
    depth = 0
    begin = start
    for i in range(start, len(s)):
        ch = s[i]
        if ch in "{[":
            if depth == 0:
                begin = i
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return s[begin:i + 1], i + 1
    return "", len(s)


def _parse_json(raw: str) -> dict[str, Any]:
    """Parse JSON from model output, handling markdown fences and minor truncation.

    Expands compact field names (e/r/n/t/s/o/p) back to canonical long names
    (entities/relations/name/type/source/target/relation) so merge_results works
    regardless of which prompt format the model used.
    """
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    def _expand(obj: dict) -> dict:
        """Expand short keys → long keys; also handle legacy 'entity'→'name'."""
        # short-key format produced by the current prompt
        if "e" in obj or "r" in obj:
            entities = []
            for e in obj.get("e", []):
                entities.append({"name": e.get("n", ""), "type": e.get("t", "Unknown")})
            relations = []
            for r in obj.get("r", []):
                relations.append({"source": r.get("s", ""), "target": r.get("o", ""), "relation": r.get("p", "")})
            return {"entities": entities, "relations": relations}
        # legacy long-key format — just fix 'entity' alias if present
        if "entities" in obj or "relations" in obj:
            for e in obj.get("entities", []):
                if "entity" in e and "name" not in e:
                    e["name"] = e.pop("entity")
        return obj

    def _try_parse(s: str) -> dict | None:
        try:
            result = json.loads(s)
            if isinstance(result, dict):
                return _expand(result)
        except json.JSONDecodeError:
            pass
        return None

    # Attempt 1: full parse
    if (r := _try_parse(cleaned)):
        return r

    # Attempt 2: extract outermost { ... } block
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        if (r := _try_parse(cleaned[start:end + 1])):
            return r

    tqdm.write(f"  [WARN] could not parse JSON, returning empty result")
    print(f"  Raw output was:\n{raw}\n")
    return {"entities": [], "relations": []}


def _stable_id(name: str) -> str:
    return hashlib.md5(name.encode()).hexdigest()[:12]


def merge_results(all_results: list[dict]) -> tuple[list[dict], list[dict]]:
    """Merge extractions from multiple docs, deduplicating by entity name."""
    entities: dict[str, dict] = {}  # name -> {id, name, type, description}
    relations: list[dict] = []
    seen_relations: set[tuple] = set()

    for result in all_results:
        for ent in result.get("entities", []):
            name = ent.get("name", "").strip()
            if not name:
                continue
            if name not in entities:
                entities[name] = {
                    "id": _stable_id(name),
                    "name": name,
                    "type": ent.get("type", "Unknown"),
                    "properties": json.dumps(
                        {"description": ent.get("description", "")}, ensure_ascii=False
                    ),
                }

        for rel in result.get("relations", []):
            src = rel.get("source", "").strip()
            tgt = rel.get("target", "").strip()
            rel_type = rel.get("relation", "").strip()
            if not src or not tgt or not rel_type:
                continue
            # Only keep relations where both ends were extracted as entities
            if src not in entities or tgt not in entities:
                continue
            key = (src, tgt, rel_type)
            if key in seen_relations:
                continue
            seen_relations.add(key)
            relations.append({
                "source_id": _stable_id(src),
                "target_id": _stable_id(tgt),
                "type": rel_type,
                "properties": json.dumps(
                    {"description": rel.get("description", "")}, ensure_ascii=False
                ),
            })

    return list(entities.values()), relations


def write_entities(path: str, entities: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "name", "type", "properties"])
        writer.writeheader()
        writer.writerows(entities)
    print(f"Wrote {len(entities)} entities -> {path}")


def write_relations(path: str, relations: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_id", "target_id", "type", "properties"])
        writer.writeheader()
        writer.writerows(relations)
    print(f"Wrote {len(relations)} relations -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract KG triples from articles via vLLM or DashScope")
    parser.add_argument(
        "--dashscope",
        action="store_true",
        help="Use the DashScope API instead of the local LLM (default: local)",
    )
    parser.add_argument(
        "--input-dir",
        default="clean_data/history",
        help="Directory containing .md article files",
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help="Directory to write entities.csv and relations.csv",
    )
    parser.add_argument(
        "--base-url",
        default=_CFG.llm.base_url,
        help="vLLM server base URL",
    )
    parser.add_argument(
        "--model",
        default=_CFG.llm.model,
        help="Model name served by vLLM",
    )
    parser.add_argument(
        "--cache-dir",
        default="data/extract_cache",
        help="Directory to cache per-file JSON results (skip already-processed files)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=_CFG.workers,
        help="Number of parallel document workers",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(input_dir.glob("*.md"))
    if not txt_files:
        print(f"No .md files found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(txt_files)} articles in {input_dir}")
    if args.dashscope:
        print("Connecting to DashScope API ...")
        client = build_dashscope_client()
    else:
        print(f"Connecting to local LLM at {args.base_url} (model={args.model}) ...")
        client = build_local_client(args.base_url, args.model)

    # Pre-chunk every file so the progress bar can track chunks. A single long
    # document yields many chunks; per-chunk progress avoids it looking stuck.
    file_chunks: dict[Path, list[str]] = {}
    for f in txt_files:
        text = f.read_text(encoding="utf-8").strip()
        file_chunks[f] = _chunk_text(text) if text else []
    total_chunks = sum(len(c) for c in file_chunks.values())
    pbar = tqdm(total=total_chunks, desc="chunks", unit="chunk")

    # Per-file worker — runs in a thread so multiple files are in-flight. Each
    # completed chunk advances the shared bar (tqdm.update is thread-safe).
    def process_one(fpath: Path) -> dict:
        chunks = file_chunks[fpath]
        cache_file = cache_dir / (fpath.stem + ".json")
        if cache_file.exists():
            with open(cache_file, encoding="utf-8") as fh:
                cached = json.load(fh)
            # Skip empty cache files from previous bad runs
            if cached.get("entities") or cached.get("relations"):
                pbar.update(len(chunks))  # keep the bar accurate for cached files
                return cached
            cache_file.unlink()  # delete and re-process
        if not chunks:
            return {"entities": [], "relations": []}
        merged: dict[str, list] = {"entities": [], "relations": []}
        for chunk in chunks:
            result = _call_llm(client, chunk)
            merged["entities"].extend(result.get("entities", []))
            merged["relations"].extend(result.get("relations", []))
            pbar.update(1)
        with open(cache_file, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, ensure_ascii=False, indent=2)
        return merged

    all_results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_one, f): f for f in txt_files}
        for future in as_completed(futures):
            f = futures[future]
            try:
                all_results.append(future.result())
            except Exception as exc:
                tqdm.write(f"  {f.name} raised {exc}")
    pbar.close()

    entities, relations = merge_results(all_results)
    print(f"\nAfter deduplication: {len(entities)} entities, {len(relations)} relations")

    if len(entities) < 100:
        print(f"[WARN] Only {len(entities)} entities — target is ≥100.")
    if len(relations) < 200:
        print(f"[WARN] Only {len(relations)} relations — target is ≥200.")

    write_entities(str(output_dir / "entities.csv"), entities)
    write_relations(str(output_dir / "relations.csv"), relations)


if __name__ == "__main__":
    main()
