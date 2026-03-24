# FastRAG

> 建议项目路径：**`D:\PythonItem\fastrag`**（与下文 PowerShell 示例一致）。

基于修订方案的 **MVP**：文档上传 → 按**字符**分块（约 500、重叠 50）→ `BAAI/bge-large-zh-v1.5` 嵌入 → **FAISS** 持久化索引 → **SSE 流式**问答，响应中带 **引用**（文件名、`chunk_id`、预览）。编排使用 **LangGraph** 小图：`retrieve` → `generate`。

LLM 通过 **OpenAI 兼容 HTTP API** 调用：默认叙事为 **阿里云 DashScope 兼容模式**；也可改为自建 **vLLM** 等（只需改 `OPENAI_BASE_URL` 与模型名）。

---

## 本地运行（Windows / macOS / Linux）

### 1. 环境

- Python **3.11+**
- 建议 8GB+ 内存（首次会下载嵌入模型与 PyTorch，体积较大）
- 可访问互联网的 LLM API（DashScope 等）

### 2. 安装

```powershell
cd D:\PythonItem\fastrag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

（Linux / macOS：`source .venv/bin/activate`）

### 3. 配置

复制环境变量模板并填写 API Key（**若根目录已有 `.env` 可跳过复制**）：

```powershell
cd D:\PythonItem\fastrag
copy .env.example .env
```

编辑 `.env`：

- `OPENAI_API_KEY`：DashScope 的 API Key（或你自建网关的 Key）
- `OPENAI_BASE_URL`：默认已为 DashScope 兼容地址；若用 vLLM，改为例如 `http://localhost:8001/v1`
- `LLM_MODEL`：与后端一致的模型名（如 `qwen-turbo` 或你在 vLLM 中部署的名称）
- `EMBEDDING_MODEL`：嵌入模型名（如 `BAAI/bge-large-zh-v1.5`）
- `FASTAG_DATA_DIR`：数据目录（用于上传文件与 FAISS 索引持久化）

### 4. 启动 API

在项目根目录（含 `app` 包）执行：

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 5. 打开前端

浏览器访问：**http://127.0.0.1:8000/**

- 上传 **PDF / TXT / Markdown**（单文件默认上限 **10MB**，见 `app/config.py`）
- 点击「流式提问」查看回答与引用列表

### 6. API 文档

- Swagger：**http://127.0.0.1:8000/docs**
- 健康检查：`GET /health`
- 就绪检查：`GET /ready`（检查数据目录可写；**不**强制探测外网 LLM，避免误杀）

### 7. 测试与离线召回脚本

```powershell
pytest tests -q
python scripts/check_recall.py
```

`scripts/check_recall.py` 读取 `evaluation/golden.json`。其中定义了本仓库约定的 **context@k**（见下）。**请先上传包含对应原文的文档并完成索引**，再把 `golden.json` 里的占位问题/子串改成你的真实用例。

---

## context@k 与手工用例（诚实描述，用于简历/README）

**context@k（本仓库约定）**：对每条手工问题，用当前 FAISS 索引做相似度检索，取 top-k 个文本片段；若在**任一片段正文**中出现 `must_contain_in_top_k_context` 所给子串，则该条记为命中。

- 用途：**回归测试 / 调 top-k、分块与嵌入**，不是随机抽样下的泛化指标。
- **请勿**在简历中写「10 条样本 92% 召回」或「固定 1.2s 延迟」等难以复现的数字；可写「提供手工用例与 context@k 判定规则（见 README）」。

---

## Phase 2+ 演进路线（当前未实现）

以下在方案中属于增强项，**未包含在本 MVP 代码中**，避免范围失控：

| 方向 | 说明 |
|------|------|
| 混合检索 | 向量 + BM25 等 |
| 重排序 | cross-encoder / bge-reranker 等 |
| 多工具智能体 | DB / HTTP 工具链扩展 |
| 全量可观测性 | Prometheus / OTel 等；MVP 仅健康检查与结构化日志占位 |
| 可选向量库 | pgvector / Chroma 等，可抽象 `VectorStore` 再迁移 |

---

## Docker Compose

```powershell
cd D:\PythonItem\fastrag
copy .env.example .env
# 若尚未配置，编辑 .env 填入 OPENAI_API_KEY 等

docker compose up --build
```

访问 **http://127.0.0.1:8000/**。首次构建与首次请求可能较慢（下载模型权重）。

---

## 简历描述示例（与实现一致、表述克制）

**项目**：FastRAG — 中文文档知识库问答  

**技术栈**：FastAPI、LangGraph（retrieve → generate）、LangChain 生态、FAISS、`bge-large-zh-v1.5`、OpenAI 兼容 API（DashScope / 可切换 vLLM）、Docker Compose  

**要点**：SSE 流式输出；检索结果以 **引用** 形式返回；上传白名单与大小限制；`pytest` 与 **context@k** 手工回归脚本；依赖版本见 `requirements.txt`。

---

## 目录结构

```
app/           FastAPI、LangGraph、入库与向量检索
static/        极简演示前端（上传 + 流式问答）
evaluation/    golden.json 手工用例
scripts/       check_recall.py
fixtures/      示例 txt 便于试跑
tests/         pytest
```

## 许可证

MIT（可按需修改）
