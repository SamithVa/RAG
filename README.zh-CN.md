[English](README.md) | **简体中文**

# 项目：学术问答RAG系统

本实验基于小规模学术PDF语料，构建并对比了三条检索增强生成（RAG）路径，使用LLM-as-Judge进行统一评测：

| 系统 | 关键词 | 功能说明 |
|--------|-----|--------------|
| **向量RAG** | `baseline` | 纯向量检索（ChromaDB）+ 重排序 → LLM |
| **KG+RAG** | `kg_rag` | 实体**知识图谱**（NetworkX/GraphML）检索 **融合** 向量文本 → LLM |
| **GraphRAG** | `graphrag` | **文档块相似图**（余弦相似度 + 共享概念），种子节点→图遍历→重排序 → LLM |

> 知识图谱以 **GraphML 文件** 存储，通过 NetworkX 在内存中查询——**无需数据库服务**。（`config.yaml` 中的 `neo4j:` 配置块和 `rag/path_reasoning.py` 为遗留代码，未使用。）

## 演示

![Academic RAG 演示：三种方法并排对比，并展示 GraphRAG 的图遍历](docs/demo/demo.gif)

Gradio 网页界面（`python app.py`）基于内置的 6 篇论文语料：

- **并排对比**：「Compare methods」标签页让向量RAG、KG+RAG、GraphRAG 同时回答同一问题。
- **检索文本块**：每个回答下列出送入 LLM 的文本块及其来源论文与页码；分数为重排序模型的 log-odds，▲/▼ 表示重排序前后的名次变化，与答案共有的词被高亮。
- **交互式图谱**：KG+RAG 显示问题链接到的实体子图，GraphRAG 显示文档块相似图的遍历路径（颜色区分论文，大节点为最终保留的块）。

演示由本地 SGLang 服务（Qwen3.5-4B + Qwen3-Embedding-4B + Qwen3-Reranker-4B，单张 A100）生成。

---

## 1. 目录结构

```
build_chroma.py        # 构建ChromaDB向量库（向量RAG和KG+RAG的文本侧共用）
build_kg.py            # 任务1：解析→抽取三元组→entities/relations CSV→kg.graphml→可视化
build_graphrag.py      # 构建文档块相似图及其ChromaDB存储
eval.py                # 任务3：运行三条路径的问答评测，LLM-as-Judge打分
graph_rag_pdf_qa.py    # 对单篇PDF直接运行GraphRAG问答（独立演示脚本）
app.py                 # Gradio网页界面（内置语料问答 + 上传PDF问答）

config.py / config.yaml # 配置（路径、模型、可调参数）；密钥从.env读取
parser.py              # PDF→Markdown缓存（可选VLM生成表格/图片摘要）
rerank.py              # 对向量粗召回候选进行精排（含返回相关性得分的接口）
confidence.py          # 运行时答案置信度评分（子系统三）
feedback.py            # 人机反馈记录与统计（子系统三）

rag/                   # KG+RAG（任务2）
  kg_rag.py            #   流水线：实体链接→子图+关键词搜索→融合→LLM（含子图N跳提取、置信度）
  entity_linking.py    #   问题→知识图谱实体（语义索引+词法回退）
  qa_cli.py            #   交互式/单问题CLI（展示置信度 + 采集人机反馈）
graphrag/
  core.py              #   概念提取、图构建、持久化
  query.py             #   种子召回→图遍历→重排序→回答
kg/
  extract_kg.py        #   LLM三元组抽取→entities.csv / relations.csv
  graph_store.py       #   CSV加载 → NetworkX MultiDiGraph → GraphML（读写）+ pyvis可视化

eval_dataset/
  documents/           #   6篇学术PDF原文
  qa.json              #   17道问答题（默认评测集）
  qa_academic.json     #   47道问答题（更大评测集）
indexed_db/            # 预构建索引（直接使用；也可用build_*脚本重建）
  parsed/              #   parser.py生成的Markdown缓存
  chroma_db/           #   向量RAG / KG+RAG文本侧向量库
  kg_db/output/        #   entities.csv, relations.csv, kg.graphml, kg_viz.html
  graphrag/            #   graph.graphml + GraphRAG的ChromaDB存储
eval_results/          # results_{timestamp}.json / .csv + feedback.jsonl（人机反馈日志）
notebooks/             # Traversal GraphRAG 可视化
Report.pdf             # 实验报告（PDF）
README.md / README.zh-CN.md / requirements.txt
```

---

## 2. 环境配置

```bash
pip install -r requirements.txt        # 或：uv pip install -r requirements.txt
```

### 模型服务（本地，OpenAI兼容接口）

使用三个本地 [SGLang](https://github.com/sgl-project/sglang) 端点（端口/模型见 `config.yaml`）：

| 角色 | 默认URL | 默认模型 |
|------|-------------|---------------|
| LLM（对话+知识图谱抽取） | `http://127.0.0.1:30000/v1` | `Qwen/Qwen3.5-4B` |
| 嵌入模型 | `http://127.0.0.1:30001/v1` | `Qwen/Qwen3-Embedding-4B`（2560维） |
| 重排序模型 | `http://127.0.0.1:30002/v1` | `Qwen/Qwen3-Reranker-4B` |

也可在 `eval.py` / `build_chroma.py` 中传入 `--dashscope` 使用DashScope云端API替代本地服务。

### `.env` 配置

密钥和KG+RAG融合参数从 `.env` 读取：

```bash
SGLANG_API_KEY=...          # 本地SGLang可填任意值
DASHSCOPE_API_KEY=...        # 仅使用--dashscope时需要
# KG+RAG融合调参（可选；以下为默认值）
FUSION_STRATEGY=weighted_fusion   # weighted_fusion | sequential_fuse | interleaved_fuse
KG_WEIGHT=0.5
KG_TOP_K=5
TEXT_TOP_K=5
SUBGRAPH_DEPTH=1
```

> **注意：** `.env` 可能包含真实API密钥，分享前请清除。

---

## 3. 构建索引

`indexed_db/` 已包含预构建索引，可直接运行 `eval.py`。如需从PDF重建：

```bash
python build_chroma.py        # 向量库  → indexed_db/chroma_db
python build_kg.py            # 知识图谱 → indexed_db/kg_db/output/kg.graphml
python build_graphrag.py      # 概念图  → indexed_db/graphrag

# 常用参数
python build_kg.py --skip-extract     # 复用已有的entities/relations CSV
python build_kg.py --visualize-only   # 仅重新生成kg_viz.html
python build_graphrag.py --rebuild    # 先清空工作目录再构建
python build_graphrag.py --viz        # 同时输出graphrag_viz.html
python build_chroma.py --rebuild      # 重建向量库
```

三个构建脚本共用同一套解析后的Markdown缓存（`parser.py` 自动运行且幂等）。

---

## 4. 任务2——KG+RAG问答（交互式）

### Gradio 网页界面

```bash
python app.py                         # http://127.0.0.1:7860
python app.py --host 0.0.0.0 --port 7860
```

网页界面支持在内置语料上切换向量RAG、KG+RAG和GraphRAG，也支持上传PDF并构建
独立的向量RAG或GraphRAG索引。模型服务可选择本地SGLang或DashScope；本地模式运行前
需启动 `config.yaml` 中配置的模型端点。

### 命令行界面

```bash
python rag/qa_cli.py                                   # 交互循环
python rag/qa_cli.py "论文提出了什么模型？"             # 单次提问
python rag/qa_cli.py --strategy weighted_fusion --kg-weight 0.6 --verbose
python rag/qa_cli.py --no-feedback                     # 关闭人机反馈采集
```

流水线：`问题 → 实体链接 → 子图+关键词搜索 → 文本检索 → 融合 → LLM`。

每次回答后，CLI 会显示该答案的**置信度评分**（高/中/低），并提示用户给出
``有帮助/无帮助''反馈；反馈写入 `eval_results/feedback.jsonl`。交互模式下输入
`stats` 可查看累计好评率等统计（详见第 6 节）。

| 融合策略 | 说明 |
|-----------------|-------------|
| `weighted_fusion` | 知识图谱三元组+文本，按权重标注（默认） |
| `sequential_fuse` | 知识图谱优先，文本补充 |
| `interleaved_fuse` | 知识图谱与文本行交替排列 |

---

## 5. 任务3——评测

```bash
python eval.py                                   # 三条路径在qa.json上评测（17题）
python eval.py --questions eval_dataset/qa_academic.json   # 更大47题评测集
python eval.py --systems baseline,graphrag       # 仅评测指定路径
python eval.py --max-questions 3                 # 快速冒烟测试
python eval.py --dashscope                        # 使用云端API
```

输出 `eval_results/results_{timestamp}.json` 和 `.csv`。

### 评分标准

- **LLM-as-Judge，三等级：** correct = 1.0，partial = 0.5，incorrect = 0.0。
- **`rating`** — 1~5分用户质量评分。
- **`hallucination`** — 是/否标记，汇总为各系统幻觉率。
- 标准答案为 **"Not answerable"**（不可回答）时，仅当模型明确拒答或表示无法从上下文判断才算正确；编造具体答案记为错误（且标记为幻觉）。

各系统指标：`mean_accuracy`、`mean_rating`、`hallucination_rate`、`mean_latency_ms`，以及按 `answer_format` 和可回答/不可回答分组的准确率。

---

## 6. 可信性评估与人机协同（子系统三）

系统在运行时为每个答案输出**置信度评分**，并采集**人机反馈**，构成可信性评估与人机协同子系统。

**置信度评分（`confidence.py`）** 采用轻量的认知不确定性（epistemic uncertainty）估计：

- 模型拒答（如 ``I cannot answer''）→ 置信度 0；
- 否则取重排序器对最终段落相关性得分的前 3 名均值（裁剪到 [0,1]）；
- 无相关性得分时退化为弱先验（有图谱证据 0.5，否则 0.2）。

置信度随答案一同输出，离散为高（≥0.66）/中（≥0.33）/低三档；`KGRAGResult.confidence`
字段、CLI 展示及 `eval.py` 的 `kg_confidence` 列均来源于此。

**人机反馈（`feedback.py`）** 交互式 CLI 在每次回答后采集 ``有帮助/无帮助'' 投票，以
JSON-Lines 写入 `eval_results/feedback.jsonl`（问题、答案、置信度、融合策略、投票）；
`summarize_feedback` 汇总为好评率，CLI 输入 `stats` 即可查看。该接口为后续偏好建模与迭代优化提供数据入口。

### 单篇 PDF 演示

```bash
python graph_rag_pdf_qa.py --pdf paper.pdf --query "What is GraphRAG?"
python graph_rag_pdf_qa.py --pdf paper.pdf --query "..." --rebuild
```

---

## 7. 结果与发现

### 7.1 17 题评测（qa.json）

GraphRAG表现最优；KG+RAG为三者中最弱：

| 系统 | 准确率 | 幻觉率 | 说明 |
|--------|----------|---------------|-------|
| 向量RAG | ~0.30–0.35 | ~53% | 纯向量RAG |
| KG+RAG | ~0.29 | ~24% | 可回答问题上最弱 |
| **GraphRAG** | **~0.47–0.53** | **~12%** | 最优；拒答可靠 |

（LLM-as-Judge存在非确定性，绝对数值在不同运行间略有波动。）

**KG+RAG为何在此语料上表现不佳：** 问题多为图片、计数和版面相关的*局部事实*（如"图中有几个示例""蓝色背景的函数名"）。实体关系三元组图恰好在**这些细节上高度抽象**，将大量勉强相关的三元组注入上下文反而诱导模型编造而非拒答。GraphRAG保留了原始文档块（细节完整），经重排序压缩为干净上下文，并在不可回答问题上可靠拒答。**本实验未实现层次化社区摘要**（Edge et al., 2024）——当前GraphRAG为文档块图/"局部搜索"变体；社区摘要适用于*全局/主题性*问题，而本评测集不包含此类问题。

> KG+RAG经过调优后缓解了部分问题：`rag/kg_rag.py` 会丢弃与问题零重叠的三元组，并使用更强的拒答指令，将其幻觉率从约41%降至约24%。

### 7.2 47 题评测（qa_academic.json，更大样本）

| 系统 | 准确率 | 用户评分 | 幻觉率 | 延迟/ms |
|--------|--------|----------|--------|---------|
| 向量RAG | **0.383** | 2.45 | 0.43 | 1884 |
| GraphRAG | 0.362 | 2.21 | 0.26 | 1239 |
| KG+RAG | 0.234 | 1.43 | 0.26 | 883 |

在更大样本上**GraphRAG 不再领先**：向量RAG（0.383）与 GraphRAG（0.362）基本持平，KG+RAG 仍最弱（0.234）。
但 GraphRAG 与 KG+RAG 的幻觉率（≈0.26）仍明显低于向量RAG（0.43）。这印证 17 题上的排名结论应谨慎外推。

### 7.3 置信度校准

KG+RAG 的平均置信度为 0.294，但**答对题目的置信度（0.268）反而略低于答错题目（0.301）**，
说明基于检索相关性的置信度校准较差——本任务正确性高度依赖图表、计数与精确数值等细粒度证据，
而检索相关性是其弱代理。这是一个有诊断价值的负面结果：可信的置信度需引入生成 logprob、证据一致性
或多视图交叉校验等额外信号（详见 `Report.pdf`）。

---

## 8. 常见问题

- **连接被拒绝 / `[rerank] falling back to vector order`** — 某个本地SGLang端点未启动；检查 `config.yaml` 中的端口是否与实际运行的服务一致，或使用 `--dashscope`。
- **`No graph at .../graph.graphml`** — 请先运行 `build_graphrag.py`。
- **`--skip-extract` 报错** — 需要已有 `entities.csv` / `relations.csv`。
- **知识图谱回答为空或质量差** — 确认 `indexed_db/kg_db/output/kg.graphml` 存在，且嵌入模型端点可访问（实体索引在首次运行时进行嵌入）。

## 参考文献

1. Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*, 2024.
2. Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*, 2024.
