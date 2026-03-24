#!/usr/bin/env python3
"""
基于当前 FastRAG 入库文档，自动构建用于 SFT 的问答数据集（50~100 条量级）。

流程：
1) 读取 data/documents.jsonl 中的已入库文档信息
2) 重新抽取文档文本并按当前分块规则生成 chunk（含 chunk_id）
3) 对每个 chunk 调用 LLM 生成 1~N 个问答候选（严格要求仅基于该 chunk）
4) 自动规则过滤 + 去重（字符串去重 + 语义去重）
5) 按分数选出目标数量，并导出：
   - 候选全集（便于人工二次筛选）
   - 最终 SFT JSONL（chat messages 格式）

注意：
- 本脚本不会修改向量库，仅消费已有入库记录。
- 生成质量仍需人工抽检，建议最终发布前手动复核 100% 样本。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from app.config import settings  # noqa: E402
from app.embedding_service import embed_texts  # noqa: E402
from app.ingest import extract_text, split_to_chunks  # noqa: E402
from app.llm_client import get_chat_model_blocking  # noqa: E402


SYSTEM_PROMPT = """你是中文数据构建助手，负责从单个知识片段生成高质量问答对。
严格要求：
1) 仅依据给定片段，不得引入外部信息，不得臆测。
2) 问题需清晰、可独立理解、与业务知识有关，避免“这是什么”这类空泛问法。
3) 答案应准确、简洁、可验证；中文输出。
4) 返回 JSON 数组，每项包含:
   - question: string
   - answer: string
   - q_type: string（factual/definition/procedure/constraint/comparison 之一）
5) 不要输出任何额外解释或 Markdown。
"""


@dataclass
class ChunkMeta:
    source: str
    doc_id: str
    chunk_id: str
    chunk_index: int
    text: str


def _normalize_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip())
    return s


def _normalize_for_dedup(s: str) -> str:
    s = _normalize_text(s).lower()
    s = re.sub(r"[^\w\u4e00-\u9fff]+", "", s)
    return s


def _infer_q_type(question: str) -> str:
    q = question
    if any(k in q for k in ["如何", "怎么", "步骤", "流程", "怎样"]):
        return "procedure"
    if any(k in q for k in ["区别", "对比", "相比", "差异"]):
        return "comparison"
    if any(k in q for k in ["条件", "限制", "要求", "前提", "注意"]):
        return "constraint"
    if any(k in q for k in ["定义", "含义", "是什么"]):
        return "definition"
    return "factual"


def _score_sample(item: dict[str, Any]) -> float:
    q = item["question"]
    a = item["answer"]
    q_len = len(q)
    a_len = len(a)

    # 长度分：过短或过长都降分
    q_score = 1.0 if 8 <= q_len <= 60 else 0.4
    a_score = 1.0 if 30 <= a_len <= 300 else 0.5

    # 问题类型分：偏向可训练的非纯定义题
    t = item.get("q_type") or _infer_q_type(q)
    t_bonus = {
        "factual": 0.9,
        "definition": 0.85,
        "procedure": 1.0,
        "constraint": 1.0,
        "comparison": 0.95,
    }.get(t, 0.85)

    # 证据齐全分
    has_meta = 1.0 if item.get("chunk_id") and item.get("source") else 0.6

    return round(q_score * 0.3 + a_score * 0.35 + t_bonus * 0.2 + has_meta * 0.15, 4)


def _read_registry() -> list[dict[str, Any]]:
    reg_path = settings.fastag_data_dir / "documents.jsonl"
    if not reg_path.is_file():
        raise FileNotFoundError(f"未找到入库记录：{reg_path}")
    rows: list[dict[str, Any]] = []
    for line in reg_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            rows.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return rows


def _collect_chunks(max_docs: int | None, max_chunks: int | None) -> list[ChunkMeta]:
    rows = _read_registry()
    if not rows:
        return []
    if max_docs is not None:
        rows = rows[:max_docs]

    chunks: list[ChunkMeta] = []
    for r in rows:
        doc_id = str(r.get("doc_id") or "")
        source = str(r.get("source") or "")
        stored_path = Path(str(r.get("stored_path") or "")).expanduser()
        if not doc_id or not source or not stored_path.is_file():
            continue
        text = extract_text(stored_path)
        split = split_to_chunks(text=text, source_name=source, doc_id=doc_id)
        for d in split:
            chunks.append(
                ChunkMeta(
                    source=source,
                    doc_id=doc_id,
                    chunk_id=str(d.metadata.get("chunk_id") or ""),
                    chunk_index=int(d.metadata.get("chunk_index") or 0),
                    text=d.page_content,
                )
            )
            if max_chunks is not None and len(chunks) >= max_chunks:
                return chunks
    return chunks


def _parse_json_array(text: str) -> list[dict[str, Any]]:
    t = text.strip()
    # 兼容模型返回 ```json ... ```
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    arr = json.loads(t)
    if not isinstance(arr, list):
        return []
    out: list[dict[str, Any]] = []
    for x in arr:
        if isinstance(x, dict):
            out.append(x)
    return out


def _generate_for_chunk(chunk: ChunkMeta, per_chunk: int) -> list[dict[str, Any]]:
    llm = get_chat_model_blocking()
    user_prompt = (
        f"请基于以下片段生成 {per_chunk} 条问答。\n"
        f"source={chunk.source}\n"
        f"doc_id={chunk.doc_id}\n"
        f"chunk_id={chunk.chunk_id}\n\n"
        "片段正文：\n"
        f"{chunk.text}\n"
    )
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)])
    content = str(resp.content)
    items = _parse_json_array(content)

    cleaned: list[dict[str, Any]] = []
    for it in items:
        q = _normalize_text(str(it.get("question") or ""))
        a = _normalize_text(str(it.get("answer") or ""))
        if not q or not a:
            continue
        q_type = str(it.get("q_type") or _infer_q_type(q))
        cleaned.append(
            {
                "question": q,
                "answer": a,
                "q_type": q_type,
                "source": chunk.source,
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "chunk_text_preview": chunk.text[:220] + ("…" if len(chunk.text) > 220 else ""),
            }
        )
    return cleaned


def _rule_filter(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in items:
        q = it["question"]
        a = it["answer"]
        if len(q) < 8:
            continue
        if len(a) < 30 or len(a) > 300:
            continue
        if any(k in a for k in ["可能", "推测", "大概", "猜测"]):
            continue
        out.append(it)
    return out


def _exact_dedup(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        key = _normalize_for_dedup(it["question"])
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def _cosine(u: list[float], v: list[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu == 0 or nv == 0:
        return 0.0
    return dot / (nu * nv)


def _semantic_dedup(items: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    if len(items) <= 1:
        return items
    questions = [it["question"] for it in items]
    vecs = embed_texts(questions)
    kept_idx: list[int] = []
    for i, vec in enumerate(vecs):
        dup = False
        for j in kept_idx:
            if _cosine(vec, vecs[j]) >= threshold:
                dup = True
                break
        if not dup:
            kept_idx.append(i)
    return [items[i] for i in kept_idx]


def _balanced_pick(items: list[dict[str, Any]], target_n: int, seed: int) -> list[dict[str, Any]]:
    random.seed(seed)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_type[it["q_type"]].append(it)

    for k in by_type:
        by_type[k].sort(key=lambda x: x["score"], reverse=True)

    # 目标占比：基础40%、中等40%、复杂20% 的近似映射
    # 将 procedure/constraint/comparison 视为复杂，definition/factual 视为基础/中等。
    hard_types = {"procedure", "constraint", "comparison"}
    easy_pool = [it for t, arr in by_type.items() if t not in hard_types for it in arr]
    hard_pool = [it for t, arr in by_type.items() if t in hard_types for it in arr]

    easy_target = int(target_n * 0.8)
    hard_target = target_n - easy_target

    selected: list[dict[str, Any]] = []
    selected.extend(easy_pool[:easy_target])
    selected.extend(hard_pool[:hard_target])

    if len(selected) < target_n:
        remain = [it for it in items if it not in selected]
        remain.sort(key=lambda x: x["score"], reverse=True)
        selected.extend(remain[: target_n - len(selected)])

    # 最终打散避免同类连在一起
    random.shuffle(selected)
    return selected[:target_n]


def _to_chat_jsonl_item(it: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": "你是严谨的中文助手。"},
            {"role": "user", "content": it["question"]},
            {"role": "assistant", "content": it["answer"]},
        ],
        "metadata": {
            "source": it["source"],
            "doc_id": it["doc_id"],
            "chunk_id": it["chunk_id"],
            "q_type": it["q_type"],
            "score": it["score"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 SFT 问答数据集（基于已入库文档）")
    parser.add_argument("--min-pairs", type=int, default=50, help="最小目标条数（默认 50）")
    parser.add_argument("--max-pairs", type=int, default=100, help="最大目标条数（默认 100）")
    parser.add_argument("--target-pairs", type=int, default=80, help="目标导出条数（默认 80）")
    parser.add_argument("--questions-per-chunk", type=int, default=2, help="每个 chunk 生成 QA 数（默认 2）")
    parser.add_argument("--max-docs", type=int, default=None, help="最多处理文档数（默认全部）")
    parser.add_argument("--max-chunks", type=int, default=120, help="最多处理 chunk 数（默认 120）")
    parser.add_argument(
        "--semantic-dedup-threshold",
        type=float,
        default=0.92,
        help="语义去重阈值（余弦相似度，默认 0.92）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--out-candidates",
        type=Path,
        default=ROOT / "evaluation" / "sft_candidates.jsonl",
        help="候选全集输出路径",
    )
    parser.add_argument(
        "--out-final",
        type=Path,
        default=ROOT / "evaluation" / "sft_train.jsonl",
        help="最终训练集输出路径",
    )
    args = parser.parse_args()

    if args.min_pairs <= 0 or args.max_pairs < args.min_pairs:
        raise ValueError("参数错误：需满足 0 < min-pairs <= max-pairs")
    target_pairs = max(args.min_pairs, min(args.target_pairs, args.max_pairs))

    print("1/6 读取入库文档并构建 chunks ...")
    chunks = _collect_chunks(max_docs=args.max_docs, max_chunks=args.max_chunks)
    if not chunks:
        print("未发现可处理的 chunk。请先上传文档并入库。")
        return 1
    print(f"chunks: {len(chunks)}")

    print("2/6 调用 LLM 生成候选 QA ...")
    candidates: list[dict[str, Any]] = []
    for i, c in enumerate(chunks, start=1):
        try:
            gen = _generate_for_chunk(c, per_chunk=args.questions_per_chunk)
        except Exception as e:
            print(f"[warn] chunk {c.chunk_id} 生成失败: {e}")
            continue
        candidates.extend(gen)
        if i % 10 == 0:
            print(f"  processed chunks: {i}/{len(chunks)}, candidates={len(candidates)}")
    print(f"raw candidates: {len(candidates)}")

    print("3/6 规则过滤 ...")
    candidates = _rule_filter(candidates)
    print(f"after rules: {len(candidates)}")

    print("4/6 去重（字符串 + 语义） ...")
    candidates = _exact_dedup(candidates)
    candidates = _semantic_dedup(candidates, threshold=args.semantic_dedup_threshold)
    print(f"after dedup: {len(candidates)}")

    print("5/6 打分并选样 ...")
    for it in candidates:
        it["q_type"] = it.get("q_type") or _infer_q_type(it["question"])
        it["score"] = _score_sample(it)
    candidates.sort(key=lambda x: x["score"], reverse=True)

    final_n = min(target_pairs, len(candidates))
    final_items = _balanced_pick(candidates, target_n=final_n, seed=args.seed)
    if len(final_items) < args.min_pairs:
        print(
            f"[warn] 最终仅 {len(final_items)} 条，低于 min-pairs={args.min_pairs}。"
            "可提高 max-chunks、questions-per-chunk 或放宽去重阈值。"
        )

    print("6/6 导出 JSONL ...")
    args.out_candidates.parent.mkdir(parents=True, exist_ok=True)
    args.out_final.parent.mkdir(parents=True, exist_ok=True)

    with args.out_candidates.open("w", encoding="utf-8") as f:
        for it in candidates:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    with args.out_final.open("w", encoding="utf-8") as f:
        for it in final_items:
            f.write(json.dumps(_to_chat_jsonl_item(it), ensure_ascii=False) + "\n")

    print(f"候选集: {args.out_candidates} ({len(candidates)} 条)")
    print(f"训练集: {args.out_final} ({len(final_items)} 条)")
    print("完成。建议对训练集做人工终审后再用于微调。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

