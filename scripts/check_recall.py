#!/usr/bin/env python3
"""
离线最小召回检查：读取 evaluation/golden.json，对每条问题做向量检索，
判断 top-k 结果正文中是否出现给定子串。

说明见 README「context@k 与手工用例」；通过/失败仅用于回归，不表示泛化召回率。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.vectorstore_faiss import similarity_search  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--golden",
        type=Path,
        default=ROOT / "evaluation" / "golden.json",
        help="手工用例 JSON 路径",
    )
    args = parser.parse_args()
    raw = args.golden.read_text(encoding="utf-8")
    data = json.loads(raw)
    k = int(data.get("k", 5))
    cases = data.get("cases") or []
    if not cases:
        print("golden.json 中无 cases，跳过。")
        return 0
    failed = 0
    for i, c in enumerate(cases):
        q = c.get("question") or ""
        needle = c.get("must_contain_in_top_k_context")
        if not q or not needle:
            print(f"[skip #{i}] 缺少 question 或 must_contain_in_top_k_context")
            continue
        docs = similarity_search(q, k=k)
        hit = any(needle in d.page_content for d in docs)
        if not hit:
            print(f"[FAIL #{i}] Q: {q!r}\n  期望 top-{k} 正文中包含: {needle!r}")
            failed += 1
        else:
            print(f"[ok #{i}] {q[:40]}…")
    if failed:
        print(f"\n共失败 {failed} 条（请先上传包含该子串的文档并完成索引，或更新 golden 用例）")
        return 1
    print("\n全部用例通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
