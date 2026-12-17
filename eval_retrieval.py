"""离线检索评测脚本：用标注问题集评估混合检索 + Rerank 的命中率。

用法：
    venv\\Scripts\\python.exe eval_retrieval.py eval_cases.json

用例文件格式（JSON 数组）：
[
  {"question": "文本切分策略如何设置？", "expected_keywords": ["切分", "chunk"]},
  {"question": "bge-m3 有哪些特点？", "expected_keywords": ["bge-m3"]}
]
说明：命中判定为 Top-K 结果中任意切片同时包含全部 expected_keywords；
若 expected_keywords 为空，则只要检索到任意切片即算命中。
"""
import asyncio
import json
import sys
from pathlib import Path

import config
import retrieval
from database import SessionLocal


def is_hit(chunks, expected_keywords) -> bool:
    if not expected_keywords:
        return bool(chunks)
    keywords = [k.lower() for k in expected_keywords]
    for chunk in chunks:
        text = (chunk.content or "").lower()
        if all(k in text for k in keywords):
            return True
    return False


async def main(cases_path: str):
    cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise SystemExit("用例文件必须是非空 JSON 数组")

    db = SessionLocal()
    total = 0
    hits_at_k = 0
    hits_at_1 = 0
    try:
        for i, case in enumerate(cases, start=1):
            question = str(case.get("question") or "").strip()
            if not question:
                continue
            expected = case.get("expected_keywords") or []
            chunks = await retrieval.retrieve_for_chat(db, question, config.RETRIEVAL_TOP_K)
            hit_k = is_hit(chunks, expected)
            hit_1 = is_hit(chunks[:1], expected)
            total += 1
            hits_at_k += 1 if hit_k else 0
            hits_at_1 += 1 if hit_1 else 0
            sources = ", ".join(sorted({c.filename for c in chunks})) or "无"
            print(f"[{i}/{len(cases)}] {'HIT ' if hit_k else 'MISS'} {question} -> {sources}")
    finally:
        db.close()

    if total == 0:
        print("没有有效用例")
        return
    print(f"\nHit@{config.RETRIEVAL_TOP_K}: {hits_at_k}/{total} ({hits_at_k / total:.1%})")
    print(f"Hit@1: {hits_at_1}/{total} ({hits_at_1 / total:.1%})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("用法: python eval_retrieval.py <cases.json>")
    asyncio.run(main(sys.argv[1]))
