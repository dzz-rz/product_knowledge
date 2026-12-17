# Product Knowledge RAG

**产品知识库智能问答系统 · 前后端单仓库**

后端：FastAPI + LangGraph + Milvus + Neo4j + PostgreSQL + MinIO；前端：FastAPI StaticFiles + 原生 HTML / CSS / JavaScript。

面向产品手册 / 说明书（PDF）的 RAG + GraphRAG 问答服务：从 PDF 入库、多模态内容清洗、混合向量检索，到知识图谱增强检索与流式回答，形成完整闭环。

> 本仓库包含 `backend/` 后端服务与 `frontend/` 静态演示页；所有密钥通过环境变量注入，仓库中不包含真实 Key。

---

## 技术亮点

1. **文档入库全链路（LangGraph 状态图）**
   PDF → MinerU 精准解析为 Markdown → 表格转自然语言 → VLM 结合上下文为图片生成说明并回填 → 结构感知切块 → 产品识别 → 向量库与知识图谱并行双写。多模态文档中的图片、表格不再是检索盲区。

2. **Dense + Sparse 混合检索**
   使用通义千问稠密 + 稀疏双向量，Milvus 中同时建立 HNSW（COSINE）与 SPARSE_INVERTED_INDEX（IP）索引，通过 `WeightedRanker` 融合；稀疏向量统一做 L2 归一化，并按产品名过滤检索范围。针对产品名、文本块、图谱实体三类集合分别设置 0.8/0.2、0.5/0.5、0.4/0.6 的融合权重。

3. **GraphRAG：从实体向量到图谱一跳，再回到 Chunk**
   LLM 从问题中抽取实体 → 实体向量在 Milvus 中召回 → 在 Neo4j 中定位种子节点与一跳邻居 → 按种子节点 2.0、邻居节点 1.0 加权，将实体权重聚合到关联 Chunk → 按 chunk_id 回表 Milvus 取原文 → 把关系路径转成文本注入生成上下文。让“跨段落、跨实体”的产品关系问题也能被召回。

4. **四路并行召回 + 两级排序**
   产品识别后并行执行向量检索、HyDE 检索、GraphRAG 检索、MCP 联网检索；前三路先通过 RRF（k=60）按排名融合去重取 Top 10，再与联网结果一起交给 Qwen Rerank 重排。重排后使用“分数断崖”自适应截断（绝对差 0.5 / 相对比例 0.25，结果数限制在 1–10），避免机械 Top-K 引入弱相关内容。

5. **多轮会话与流式体验**
   基于 LangGraph `AsyncPostgresSaver` 按 `thread_id` 持久化会话状态；查询与入库均通过 SSE 推送 `step`、`answer_delta`、`source` 等事件，前端可实时展示节点进度、逐字答案与引用来源。

6. **工程可靠性细节**
   全异步调用链；Embedding 分批请求（10 条/批）+ 指数退避重试；LLM 图谱抽取使用信号量限制并发（5）；Neo4j 使用 `MERGE` 与托管写事务保证幂等；入库按产品/文件先删后写；并行检索节点失败隔离，由融合节点统一判定终止；纯 HTTP + AWS V4 签名的 MinIO 客户端；私有桶图片经后端 `/files` 代理读取，避免浏览器 403。

7. **提示词工程化**
   提示词以 Markdown 文件独立维护、运行时异步加载，配合 JSON 输出解析；图谱抽取使用 9 类实体与 9 类关系的白名单约束，降低 LLM 开放抽取的噪声。

8. **可量化评估**
   内置 RAGAS 离线评估脚本，覆盖上下文相关性、上下文召回率、上下文精确度、忠实度、答案相关性 5 项指标，输出逐条明细与汇总 JSON。

9. **可视化前端**
   上传页按解析节点实时展示进度（SSE `step` 事件），问答页以双气泡布局流式拼接答案并展示引用来源；FastAPI 直接挂载 `static/`，无需 Node 构建链。

---

## 系统架构

```mermaid
flowchart LR
    subgraph INGEST[文档入库]
        direction TB
        A[PDF 上传] --> B[MinerU 解析 Markdown]
        B --> C[表格自然语言化]
        C --> D[图片 VLM 说明 + MinIO]
        D --> E[结构感知切块]
        E --> F[产品识别]
        F --> G[(Milvus 向量库)]
        F --> H[(Neo4j 知识图谱)]
    end

    subgraph QUERY[在线问答]
        direction TB
        Q[用户问题] --> I[意图识别]
        I --> P[产品识别]
        P --> R1[向量检索]
        P --> R2[HyDE 检索]
        P --> R3[GraphRAG 检索]
        P --> R4[MCP 联网检索]
        R1 --> F1[RRF 融合 Top10]
        R2 --> F1
        R3 --> F1
        F1 --> RR[Qwen 重排 + 自适应截断]
        R4 --> RR
        RR --> GEN[流式生成 + 来源标注]
    end

    G -.-> R1
    G -.-> R2
    G -.-> R3
    H -.-> R3

    UI[前端页面 :8001] -->|上传 PDF| A
    UI -->|提问| Q
```

---

## 核心链路

### 1. 文档入库

1. **上传与存储**：`POST /ingest/upload` 接收 PDF，写入临时文件并上传 MinIO，返回可访问的文件地址。
2. **PDF 解析**：异步调用 MinerU 精准解析 API，轮询任务、流式下载结果包并解压，得到 Markdown 与图片目录；解析完成后自动把 Markdown 表格转写为自然语言。
3. **图片理解**：扫描 Markdown 中的图片引用，截取上下文段落与图片一起送入 VLM（`qwen-vl-ocr`），生成图片说明；图片上传 MinIO 后替换为可访问地址。
4. **结构感知切块**：`MarkdownHeaderTextSplitter` 按 H1–H6 切分，再用 `markdown_chunker` 以 100 / 300 / 500 字符的软硬阈值二次切块；无标题内容由 LLM 生成标题。
5. **产品识别**：取前 5 个 chunk 交给 LLM 归纳产品名，向量化后在产品集合中查重，避免同一产品重复入库。
6. **并行双写**：切块批量向量化后写入 `chunk_collection`；同时按产品清理旧图谱/实体数据，逐 chunk 抽取实体与关系，写入 Neo4j 与 `entity_collection`。

### 2. 在线问答

```
意图识别 → 产品识别 → ┌ 向量检索  ┐
                     ├ HyDE 检索 ├→ RRF(k=60) → Qwen 重排 → 流式生成
                     ├ GraphRAG  ┘                    ↑
                     └ MCP 联网检索 ──────────────────┘
```

- **意图识别**：判断问题是否属于本项目知识域，不相关直接结束，减少无效检索。
- **产品识别**：LLM 输出规范化问题与产品名，再用产品名向量召回，作为后续检索的过滤条件。
- **HyDE**：先生成假设性答案，再对答案做混合向量检索，提升短问题、口语化问题的召回率。
- **GraphRAG**：实体抽取 → 实体混合召回 → Neo4j 种子节点与一跳邻居 → 实体权重聚合到 Chunk → 回表取原文与关系文本。
- **融合与重排**：RRF 按各召回列表排名融合并去重；Qwen Rerank 统一打分后按“断崖阈值”截断，兼顾相关性与上下文数量。
- **生成与引用**：最终上下文与多轮消息交给 LLM 流式生成，同时推送来源（文件 / 网页）及图片代理地址。

### 3. Milvus 集合与索引

| 集合 | 用途 | 稠密索引 | 稀疏索引 | 融合权重 |
|---|---|---|---|---|
| `product_collection` | 产品名召回与去重 | HNSW · COSINE | SPARSE_INVERTED_INDEX · IP | 0.8 / 0.2 |
| `chunk_collection` | 文本块混合检索 | HNSW · COSINE | SPARSE_INVERTED_INDEX · IP | 0.5 / 0.5 |
| `entity_collection` | 图谱实体语义召回 | HNSW · COSINE | SPARSE_INVERTED_INDEX · IP | 0.4 / 0.6 |

HNSW 参数：`M=16`、`efConstruction=200`；稀疏索引 `drop_ratio_build=0.2`。

### 4. 知识图谱建模

- 节点：`Chunk` 与 `Entity`；实体在统一 `Entity` 标签基础上动态附加业务类型标签。
- 关系：`MENTIONS`（Chunk → Entity）以及 9 类业务关系（如 `HAS_FEATURE`、`HAS_COMPONENT`、`TROUBLESHOOTING` 等）。
- 写入：`MERGE` 保证幂等，`execute_write` 托管事务保证实体、Chunk 关联与实体关系整体一致。

---

## 技术栈

| 层次 | 技术 |
|---|---|
| API 服务 | Python 3.12、FastAPI、SSE 流式响应 |
| 前端 | FastAPI StaticFiles、原生 HTML / CSS / JavaScript、SSE |
| Agent 编排 | LangGraph、LangChain |
| 大模型 / 多模态 | 通义千问：`qwen3.8-max`、`qwen-vl-ocr`、`qwen3.7-text-embedding`、`qwen3-rerank`（DashScope / 百炼） |
| 向量数据库 | Milvus 2.6（HNSW + 稀疏倒排索引 + WeightedRanker） |
| 图数据库 | Neo4j 5 |
| 关系数据库 | PostgreSQL 16（LangGraph 会话检查点） |
| 对象存储 | MinIO（纯 HTTP + AWS V4 签名客户端） |
| 文档解析 | MinerU 精准解析 API |
| 联网检索 | 百炼 MCP WebSearch |
| 评估 | RAGAS |
| 工程化 | uv、Docker Compose、loguru、httpx、pydantic |

---

## API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/ingest/upload` | 上传 PDF（multipart），SSE 返回节点进度与完成事件 |
| `POST` | `/query` | 提问，SSE 返回步骤、答案增量与来源 |
| `GET` | `/files/{object_name}` | 私有 MinIO 桶对象代理（图片 / 文件） |

启动后可在 `/docs` 查看 FastAPI 自动生成的接口文档。

```bash
curl -N -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"如何用万用表测直流电流？","thread_id":"demo-1"}'
```

SSE 事件示例：

```text
event: step
data: {"node":"vector_retrieve","status":"success"}

event: answer_delta
data: "将红表笔插入..."

event: source
data: [{"title":"万用表说明书.pdf","url":"http://127.0.0.1:8000/files/...","source":"file"}]
```

---

## 前端

- **上传页**：选择 / 拖拽 PDF 后自动上传，按 8 个解析节点实时显示进度，全部完成后提示成功。
- **问答页**：AI 与用户双气泡布局，通过 SSE 逐字拼接答案，并展示引用来源。
- **导航**：底部固定「上传 / 问答」两个入口；FastAPI 挂载 `static/`，默认端口 8001，无需构建步骤。
- 后端地址位于 `frontend/static/app.js` 的 `BACKEND_URL` 常量，可按部署地址修改。

---

## 快速开始

**前置条件**：Docker / Docker Compose、[uv](https://github.com/astral-sh/uv)、Python 3.12、DashScope API Key、MinerU Token。

```bash
# 1. 启动依赖服务（Milvus + etcd + MinIO + PostgreSQL + Neo4j）
cd backend/docker
# compose 会读取同目录下的 docker/.env，至少配置：
# POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB
# NEO4JUSER / NEO4JPASSWORD
docker compose up -d
cd ..

# 2. 配置后端
cp .env.example .env
# 填写 DASHSCOPE_API_KEY、MINERU_TOKEN 及各数据库账号密码

# 3. 安装依赖并启动后端
uv sync
uv run fastapi dev main.py

# 4. 新开终端，启动前端
cd ../frontend
uv sync
uv run python main.py
```

后端默认运行在 `http://127.0.0.1:8000`，前端默认运行在 `http://127.0.0.1:8001`。

默认端口：

| 服务 | 端口 |
|---|---|
| FastAPI | 8000 |
| Milvus | 19530 |
| MinIO API / Console | 9000 / 9001 |
| PostgreSQL | 宿主机 5433（容器 5432） |
| Neo4j Browser / Bolt | 7474 / 7687 |

> 若使用 Compose 默认映射，请将 `backend/conf/app_config.yaml` 中 `postgre.port` 调整为 5433。联网检索由 `web.ensure_web_btn` 开关控制，默认关闭；开启需百炼 MCP WebSearch 权限。

---

## 目录结构

```text
product_knowledge/
├── backend/
│   ├── apis/              # FastAPI 路由：ingest / query / files
│   ├── workflows/
│   │   ├── ingest/        # LangGraph 入库图与节点
│   │   └── query/         # LangGraph 检索图与节点
│   ├── agents/            # LLM / VLM 客户端、链式调用
│   │   └── prompts/       # Markdown 提示词（运行时加载）
│   ├── clients/           # Milvus / Neo4j / PostgreSQL / MinIO / MinerU
│   ├── repositories/      # Neo4j Cypher 仓储
│   ├── extractors/        # Milvus 集合封装与混合检索
│   ├── schemas/           # 状态、上下文、实体关系与结果模型
│   ├── utils/             # 嵌入、归一化、重排、表格转写、日志
│   ├── eval/              # RAGAS 评估脚本与 QA 数据集
│   ├── docker/            # 依赖服务 Compose 编排
│   └── main.py            # 后端入口
├── frontend/
│   ├── main.py            # 静态页服务（FastAPI StaticFiles）
│   └── static/            # index.html / app.js / style.css
└── README.md
```

---

## 评估

```bash
cd backend

# 默认评估 eval/dataset 下全部 CSV，结果写入 eval/ragas_eval_result.json
uv run python -m eval.ragas_eval

# 指定数据集与输出
uv run python -m eval.ragas_eval -i eval/dataset/万用表.csv -o eval/result.json
```

评估包含 5 项指标：Context Relevance、Context Recall、Context Precision、Faithfulness、Answer Relevancy。脚本会真实跑完整查询链路，逐条输出上下文数量、答案长度、各指标得分与失败原因；评估结果依赖数据集与模型版本，仓库不固化分数。

---

## 设计取舍

- **为什么在向量 RAG 之外再加 GraphRAG**：产品手册中的“部件—功能—操作—故障”关系跨段落分布，单靠 chunk 相似度容易召回孤立的段落；图谱一跳扩展可以把相关实体对应的 Chunk 一并带回，并用实体权重排序。
- **为什么采用稠密 + 稀疏混合检索**：产品名、型号、错误码、专有名词更适合稀疏匹配，口语化描述更适合稠密语义；两路融合能覆盖不同提问方式。
- **为什么把表格和图片转成文本**：说明书中的参数表、接线图信息密度高，直接切块会丢失结构；转写为自然语言后才能进入统一的检索链路。
- **为什么重排后做自适应截断**：固定 Top-K 会同时带来“上下文不足”和“弱相关内容干扰”两种风险，按分数断崖截断更贴近“够用即可”的生成需求。

---

## 说明

- 本仓库包含 `backend/` 后端与 `frontend/` 前端；前端是无构建步骤的静态演示页。
- 所有密钥、账号、密码均通过 `.env` 注入，`backend/conf/app_config.yaml` 只引用 `${oc.env:...}`，不包含真实凭证。
- 示例 PDF 与运行数据未纳入版本库。
