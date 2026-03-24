from __future__ import annotations

from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from app.config import settings
from app.llm_client import get_chat_model_blocking
from app.vectorstore_faiss import similarity_search


class RAGState(TypedDict):
    question: str
    context: str
    sources: list[dict]
    answer: str


def node_retrieve(state: RAGState) -> RAGState:
    q = state["question"]
    docs = similarity_search(q, k=settings.retrieve_top_k)
    if not docs:
        return {
            **state,
            "context": "",
            "sources": [],
        }
    blocks = []
    sources: list[dict] = []
    for i, d in enumerate(docs, start=1):
        blocks.append(f"[{i}] (chunk_id={d.metadata.get('chunk_id')})\n{d.page_content}")
        sources.append(
            {
                "rank": i,
                "chunk_id": d.metadata.get("chunk_id"),
                "source": d.metadata.get("source"),
                "doc_id": d.metadata.get("doc_id"),
                "preview": d.page_content[:200] + ("…" if len(d.page_content) > 200 else ""),
            }
        )
    return {**state, "context": "\n\n".join(blocks), "sources": sources}


def node_generate(state: RAGState) -> RAGState:
    q = state["question"]
    ctx = state["context"]
    if not ctx.strip():
        return {
            **state,
            "answer": "知识库中暂无相关内容，请先上传文档并完成索引。",
        }
    system = (
        "你是严谨的中文助手。请仅根据用户提供的引用片段回答问题；"
        "若引用不足以回答，请明确说明。回答中可使用 [1]、[2] 等形式指向引用编号。"
    )
    human = f"用户问题：{q}\n\n引用片段：\n{ctx}"
    llm = get_chat_model_blocking()
    out = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
    text = out.content if isinstance(out, AIMessage) else str(out)
    return {**state, "answer": text}


def build_rag_graph():
    g = StateGraph(RAGState)
    g.add_node("retrieve", node_retrieve)
    g.add_node("generate", node_generate)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


_rag_app = None


def get_rag_app():
    global _rag_app
    if _rag_app is None:
        _rag_app = build_rag_graph()
    return _rag_app


def run_rag_sync(question: str) -> RAGState:
    app = get_rag_app()
    return app.invoke(
        {"question": question, "context": "", "sources": [], "answer": ""}
    )


def run_retrieve_only(question: str) -> RAGState:
    return node_retrieve(
        {"question": question, "context": "", "sources": [], "answer": ""}
    )
