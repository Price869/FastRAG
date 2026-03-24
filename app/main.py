from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import settings
from app.ingest import ingest_file, new_doc_id
from app.llm_client import get_chat_model_streaming
from app.rag_graph import run_rag_sync, run_retrieve_only
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", base, flags=re.UNICODE)
    return base or "upload.bin"


def ensure_data_dirs() -> None:
    settings.fastag_data_dir.mkdir(parents=True, exist_ok=True)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_data_dirs()
    yield


app = FastAPI(title="FastRAG", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    issues: list[str] = []
    try:
        settings.faiss_dir.mkdir(parents=True, exist_ok=True)
        if not settings.faiss_dir.is_dir() or not settings.uploads_dir.is_dir():
            issues.append("data_dirs_missing")
    except OSError:
        issues.append("data_dirs_not_writable")
    # 嵌入模型首次加载较慢，不强制在 /ready 加载；仅检查索引目录可写
    return {"ready": len(issues) == 0, "issues": issues}


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)


@app.post("/api/v1/chat")
async def chat(req: ChatRequest) -> dict:
    try:
        state = await run_in_threadpool(run_rag_sync, req.question)
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return {
        "answer": state["answer"],
        "sources": state["sources"],
    }


@app.post("/api/v1/chat/stream")
async def chat_stream(req: ChatRequest):
    try:
        retrieved = await run_in_threadpool(run_retrieve_only, req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    sources = retrieved.get("sources") or []
    ctx = retrieved.get("context") or ""

    async def gen():
        yield "data: " + json.dumps({"type": "sources", "sources": sources}, ensure_ascii=False) + "\n\n"
        if not ctx.strip():
            yield "data: " + json.dumps(
                {"type": "delta", "content": "知识库中暂无相关内容，请先上传文档。"},
                ensure_ascii=False,
            ) + "\n\n"
            yield "data: " + json.dumps({"type": "done"}, ensure_ascii=False) + "\n\n"
            return
        system = (
            "你是严谨的中文助手。请仅根据用户提供的引用片段回答问题；"
            "若引用不足以回答，请明确说明。回答中可使用 [1]、[2] 等形式指向引用编号。"
        )
        human = f"用户问题：{req.question}\n\n引用片段：\n{ctx}"
        messages = [
            SystemMessage(content=system),
            HumanMessage(content=human),
        ]
        try:
            llm = get_chat_model_streaming()
        except ValueError as e:
            yield "data: " + json.dumps({"type": "error", "detail": str(e)}, ensure_ascii=False) + "\n\n"
            return
        try:
            async for chunk in llm.astream(messages):
                if isinstance(chunk, AIMessageChunk) and chunk.content:
                    yield "data: " + json.dumps(
                        {"type": "delta", "content": chunk.content},
                        ensure_ascii=False,
                    ) + "\n\n"
        except Exception as e:
            yield "data: " + json.dumps({"type": "error", "detail": str(e)}, ensure_ascii=False) + "\n\n"
            return
        yield "data: " + json.dumps({"type": "done"}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/v1/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    safe_name = sanitize_filename(file.filename)
    suf = Path(safe_name).suffix.lower()
    if suf not in settings.allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"不允许的文件类型：{suf}，允许：{sorted(settings.allowed_extensions)}",
        )
    body = await file.read()
    if len(body) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"文件过大，上限 {settings.max_upload_bytes} 字节",
        )
    ensure_data_dirs()
    doc_id = new_doc_id()
    dest = settings.uploads_dir / f"{doc_id}_{safe_name}"
    dest.write_bytes(body)
    try:
        n = await run_in_threadpool(ingest_file, dest, safe_name, doc_id)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"入库失败：{e}") from e
    return {"doc_id": doc_id, "filename": safe_name, "chunks": n}


@app.get("/api/v1/documents")
def list_documents() -> dict:
    reg_path = settings.fastag_data_dir / "documents.jsonl"
    if not reg_path.is_file():
        return {"documents": []}

    docs: list[dict] = []
    with reg_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                continue

            doc_id = str(item.get("doc_id") or "")
            source = str(item.get("source") or "")
            num_chunks = int(item.get("num_chunks") or 0)
            chunk_ids = [f"{doc_id}:{i}" for i in range(num_chunks)] if doc_id and num_chunks > 0 else []
            docs.append(
                {
                    "doc_id": doc_id,
                    "source": source,
                    "num_chunks": num_chunks,
                    "chunk_ids": chunk_ids,
                }
            )
    return {"documents": docs}


@app.get("/")
def root() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if index.is_file():
        return FileResponse(index)
    raise HTTPException(status_code=404, detail="前端 static/index.html 未找到")


if STATIC_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(STATIC_DIR), html=True), name="ui")
