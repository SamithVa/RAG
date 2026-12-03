**English** | [简体中文](README.zh-CN.md)

# Academic QA RAG System

This project builds three retrieval-augmented generation (RAG) pipelines over a small corpus of academic PDFs and compares them with a single LLM-as-Judge evaluation:

| System | Key | What it does |
|--------|-----|--------------|
| **Vector RAG** | `baseline` | Pure vector retrieval (ChromaDB) + reranking → LLM |
| **KG+RAG** | `kg_rag` | Entity **knowledge graph** (NetworkX/GraphML) retrieval **fused** with vector text → LLM |
| **GraphRAG** | `graphrag` | **Chunk similarity graph** (cosine similarity + shared concepts): seed nodes → graph traversal → reranking → LLM |

> The knowledge graph is stored as a **GraphML file** and queried in memory through NetworkX, so **no database server is needed**. (The `neo4j:` block in `config.yaml` and `rag/path_reasoning.py` are legacy code and unused.)

## Demo

![Academic RAG demo: the three methods side by side, then GraphRAG's graph traversal](docs/demo/demo.gif)

The Gradio web UI (`python app.py`) runs on the bundled 6-paper corpus:

- **Side-by-side comparison**: the "Compare methods" tab has Vector RAG, KG+RAG and GraphRAG answer the same question at once.
- **Retrieved chunks**: each answer lists the text chunks sent to the LLM, with their source paper and page. Scores are the reranker's log-odds, ▲/▼ shows how far a chunk moved after reranking, and words shared with the answer are highlighted.
- **Interactive graphs**: KG+RAG shows the entity subgraph linked to the question; GraphRAG shows the traversal path over the chunk similarity graph (colored by paper, large nodes are the chunks that were kept).

The demo was produced with local SGLang servers (Qwen3.5-4B + Qwen3-Embedding-4B + Qwen3-Reranker-4B on a single A100).

---

## 1. Directory layout

```
build_chroma.py        # Build the ChromaDB vector store (shared by Vector RAG and the text side of KG+RAG)
build_kg.py            # Task 1: parse → extract triples → entities/relations CSV → kg.graphml → visualization
build_graphrag.py      # Build the chunk similarity graph and its ChromaDB store
eval.py                # Task 3: run QA for all three pipelines, scored by LLM-as-Judge
graph_rag_pdf_qa.py    # Run GraphRAG QA directly on a single PDF (standalone demo script)
app.py                 # Gradio web UI (bundled-corpus QA + uploaded-PDF QA)

config.py / config.yaml # Configuration (paths, models, tunables); secrets are read from .env
parser.py              # PDF → Markdown cache (optional VLM summaries of tables/figures)
rerank.py              # Reranks the vector-recall candidates (includes an API that returns relevance scores)
confidence.py          # Runtime answer confidence scoring (subsystem 3)
feedback.py            # Human feedback logging and statistics (subsystem 3)

rag/                   # KG+RAG (Task 2)
  kg_rag.py            #   Pipeline: entity linking → subgraph + keyword search → fusion → LLM (N-hop subgraphs, confidence)
  entity_linking.py    #   Question → KG entities (semantic index + lexical fallback)
  qa_cli.py            #   Interactive / single-question CLI (shows confidence, collects feedback)
graphrag/
  core.py              #   Concept extraction, graph construction, persistence
  query.py             #   Seed recall → graph traversal → reranking → answer
kg/
  extract_kg.py        #   LLM triple extraction → entities.csv / relations.csv
  graph_store.py       #   CSV loading → NetworkX MultiDiGraph → GraphML (read/write) + pyvis visualization

eval_dataset/
  documents/           #   The 6 source PDFs
  qa.json              #   17 QA questions (default eval set)
  qa_academic.json     #   47 QA questions (larger eval set)
indexed_db/            # Prebuilt indexes (ready to use; rebuild with the build_* scripts)
  parsed/              #   Markdown cache produced by parser.py
  chroma_db/           #   Vector store for Vector RAG / the KG+RAG text side
  kg_db/output/        #   entities.csv, relations.csv, kg.graphml, kg_viz.html
  graphrag/            #   graph.graphml + GraphRAG's ChromaDB store
eval_results/          # results_{timestamp}.json / .csv + feedback.jsonl (human feedback log)
notebooks/             # Traversal GraphRAG visualization
Report.pdf             # Project report (PDF)
README.md / README.zh-CN.md / requirements.txt
```

---

## 2. Setup

```bash
pip install -r requirements.txt        # or: uv pip install -r requirements.txt
```

### Model servers (local, OpenAI-compatible)

Three local [SGLang](https://github.com/sgl-project/sglang) endpoints are used (ports and models are set in `config.yaml`):

| Role | Default URL | Default model |
|------|-------------|---------------|
| LLM (chat + KG extraction) | `http://127.0.0.1:30000/v1` | `Qwen/Qwen3.5-4B` |
| Embedding | `http://127.0.0.1:30001/v1` | `Qwen/Qwen3-Embedding-4B` (2560-dim) |
| Reranker | `http://127.0.0.1:30002/v1` | `Qwen/Qwen3-Reranker-4B` |

You can also pass `--dashscope` to `eval.py` / `build_chroma.py` to use the DashScope cloud API instead of local servers.

### `.env`

Secrets and the KG+RAG fusion parameters are read from `.env`:

```bash
SGLANG_API_KEY=...          # any value works for local SGLang
DASHSCOPE_API_KEY=...        # only needed with --dashscope
# KG+RAG fusion tuning (optional; defaults shown)
FUSION_STRATEGY=weighted_fusion   # weighted_fusion | sequential_fuse | interleaved_fuse
KG_WEIGHT=0.5
KG_TOP_K=5
TEXT_TOP_K=5
SUBGRAPH_DEPTH=1
```

> **Note:** `.env` may contain real API keys. Clear them before sharing.

---

## 3. Building the indexes

`indexed_db/` already contains prebuilt indexes, so `eval.py` runs as is. To rebuild from the PDFs:

```bash
python build_chroma.py        # vector store    → indexed_db/chroma_db
python build_kg.py            # knowledge graph → indexed_db/kg_db/output/kg.graphml
python build_graphrag.py      # concept graph   → indexed_db/graphrag

# Common options
python build_kg.py --skip-extract     # reuse existing entities/relations CSVs
python build_kg.py --visualize-only   # only regenerate kg_viz.html
python build_graphrag.py --rebuild    # clear the working directory before building
python build_graphrag.py --viz        # also write graphrag_viz.html
python build_chroma.py --rebuild      # rebuild the vector store
```

All three build scripts share the same parsed Markdown cache (`parser.py` runs automatically and is idempotent).

---

## 4. Task 2: KG+RAG QA (interactive)

### Gradio web UI

```bash
python app.py                         # http://127.0.0.1:7860
python app.py --host 0.0.0.0 --port 7860
```

The web UI switches between Vector RAG, KG+RAG and GraphRAG on the bundled corpus, and can also take an uploaded PDF and build a separate Vector RAG or GraphRAG index for it. The model backend can be local SGLang or DashScope; in local mode, start the endpoints configured in `config.yaml` first.

### Command line

```bash
python rag/qa_cli.py                                   # interactive loop
python rag/qa_cli.py "What model does the paper propose?"   # single question
python rag/qa_cli.py --strategy weighted_fusion --kg-weight 0.6 --verbose
python rag/qa_cli.py --no-feedback                     # turn off feedback collection
```

Pipeline: `question → entity linking → subgraph + keyword search → text retrieval → fusion → LLM`.

After each answer the CLI shows a **confidence score** (high/medium/low) and asks for "helpful / not helpful" feedback, which is written to `eval_results/feedback.jsonl`. In interactive mode, type `stats` to see running statistics such as the helpful rate (see Section 6).

| Fusion strategy | Description |
|-----------------|-------------|
| `weighted_fusion` | KG triples + text, labeled by weight (default) |
| `sequential_fuse` | KG first, text as a supplement |
| `interleaved_fuse` | KG and text lines interleaved |

---

## 5. Task 3: Evaluation

```bash
python eval.py                                   # all three pipelines on qa.json (17 questions)
python eval.py --questions eval_dataset/qa_academic.json   # larger 47-question set
python eval.py --systems baseline,graphrag       # only the listed pipelines
python eval.py --max-questions 3                 # quick smoke test
python eval.py --dashscope                        # use the cloud API
```

Outputs `eval_results/results_{timestamp}.json` and `.csv`.

### Scoring

- **LLM-as-Judge, three levels:** correct = 1.0, partial = 0.5, incorrect = 0.0.
- **`rating`**: a 1–5 user-quality score.
- **`hallucination`**: a yes/no flag, aggregated into a per-system hallucination rate.
- When the reference answer is **"Not answerable"**, the response is correct only if the model explicitly declines or says the context does not allow an answer; a made-up specific answer is incorrect (and flagged as a hallucination).

Per-system metrics: `mean_accuracy`, `mean_rating`, `hallucination_rate`, `mean_latency_ms`, plus accuracy broken down by `answer_format` and by answerable / not answerable.

---

## 6. Trustworthiness and human-in-the-loop (subsystem 3)

At runtime the system outputs a **confidence score** for every answer and collects **human feedback**; together these form the trustworthiness and human-in-the-loop subsystem.

**Confidence scoring (`confidence.py`)** is a lightweight estimate of epistemic uncertainty:

- If the model declines (e.g. "I cannot answer"), confidence is 0.
- Otherwise it is the mean of the reranker's top-3 relevance scores for the final passages (clipped to [0, 1]).
- Without relevance scores it falls back to a weak prior (0.5 with KG evidence, otherwise 0.2).

Confidence is returned with the answer and binned into high (≥0.66) / medium (≥0.33) / low. The `KGRAGResult.confidence` field, the CLI display and the `kg_confidence` column in `eval.py` all come from it.

**Human feedback (`feedback.py`)**: after each answer the interactive CLI collects a "helpful / not helpful" vote and appends it as JSON Lines to `eval_results/feedback.jsonl` (question, answer, confidence, fusion strategy, vote). `summarize_feedback` aggregates these into a helpful rate, shown by typing `stats` in the CLI. This gives a data entry point for later preference modeling and iterative improvement.

### Single-PDF demo

```bash
python graph_rag_pdf_qa.py --pdf paper.pdf --query "What is GraphRAG?"
python graph_rag_pdf_qa.py --pdf paper.pdf --query "..." --rebuild
```

---

## 7. Results and findings

### 7.1 17-question evaluation (qa.json)

GraphRAG performs best; KG+RAG is the weakest of the three:

| System | Accuracy | Hallucination rate | Notes |
|--------|----------|--------------------|-------|
| Vector RAG | ~0.30–0.35 | ~53% | Pure vector RAG |
| KG+RAG | ~0.29 | ~24% | Weakest on answerable questions |
| **GraphRAG** | **~0.47–0.53** | **~12%** | Best; declines reliably |

(LLM-as-Judge is non-deterministic, so absolute numbers vary slightly between runs.)

**Why KG+RAG underperforms on this corpus:** most questions ask for *local facts* about figures, counts and layout (e.g. "how many examples are in the figure", "the function name on the blue background"). An entity-relation triple graph is **highly abstract on exactly these details**, and injecting many loosely related triples into the context pushes the model to make things up instead of declining. GraphRAG keeps the original chunks (details intact), compresses them into a clean context through reranking, and declines reliably on unanswerable questions. **Hierarchical community summaries (Edge et al., 2024) are not implemented here**: the current GraphRAG is a chunk-graph / "local search" variant. Community summaries suit *global / thematic* questions, which this eval set does not contain.

> Tuning eased part of the problem for KG+RAG: `rag/kg_rag.py` drops triples with zero overlap with the question and uses a stronger refusal instruction, which cut its hallucination rate from about 41% to about 24%.

### 7.2 47-question evaluation (qa_academic.json, larger sample)

| System | Accuracy | User rating | Hallucination rate | Latency (ms) |
|--------|----------|-------------|--------------------|--------------|
| Vector RAG | **0.383** | 2.45 | 0.43 | 1884 |
| GraphRAG | 0.362 | 2.21 | 0.26 | 1239 |
| KG+RAG | 0.234 | 1.43 | 0.26 | 883 |

On the larger sample **GraphRAG no longer leads**: Vector RAG (0.383) and GraphRAG (0.362) are roughly tied, and KG+RAG is still the weakest (0.234). GraphRAG and KG+RAG still hallucinate clearly less (≈0.26) than Vector RAG (0.43). This shows the 17-question ranking should be generalized with care.

### 7.3 Confidence calibration

KG+RAG's mean confidence is 0.294, but **correct answers have slightly lower confidence (0.268) than incorrect ones (0.301)**, so retrieval-relevance-based confidence is poorly calibrated. Correctness on this task depends heavily on fine-grained evidence such as figures, counts and exact numbers, for which retrieval relevance is a weak proxy. This is a useful negative result: trustworthy confidence needs extra signals such as generation logprobs, evidence consistency or multi-view cross-checking (see `Report.pdf`).

---

## 8. Troubleshooting

- **Connection refused / `[rerank] falling back to vector order`**: a local SGLang endpoint is not running. Check that the ports in `config.yaml` match the running servers, or use `--dashscope`.
- **`No graph at .../graph.graphml`**: run `build_graphrag.py` first.
- **`--skip-extract` fails**: it needs existing `entities.csv` / `relations.csv`.
- **KG answers are empty or poor**: make sure `indexed_db/kg_db/output/kg.graphml` exists and the embedding endpoint is reachable (the entity index is embedded on first run).

## References

1. Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*, 2024.
2. Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*, 2024.
