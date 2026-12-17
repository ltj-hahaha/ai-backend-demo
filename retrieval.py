import re
import time

import httpx
from openai import RateLimitError, APIConnectionError, APITimeoutError
from sqlalchemy import or_
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

import config
import models


# ==================== 向量化 ====================

@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(4),
    before_sleep=lambda rs: print(f"⚠️ 向量化请求失败，正在第 {rs.attempt_number} 次重试..."),
)
async def embed_batch(texts: list[str]):
    return await config.embedding_client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=texts,
    )


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量向量化：按批请求 embedding 接口，减少网络往返"""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), config.EMBEDDING_BATCH_SIZE):
        batch = texts[start:start + config.EMBEDDING_BATCH_SIZE]
        response = await embed_batch(batch)
        vectors.extend(
            item.embedding for item in sorted(response.data, key=lambda d: d.index)
        )
    return vectors


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(4),
    before_sleep=lambda rs: print(f"⚠️ 查询向量化失败，正在第 {rs.attempt_number} 次重试..."),
)
async def create_query_embedding(text: str) -> list[float]:
    response = await config.embedding_client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding


# ==================== Query 改写（多轮指代消解） ====================

async def rewrite_query(question: str, history) -> str:
    """将多轮追问改写为可独立检索的完整问题；无历史或失败时返回原问题"""
    if not config.ENABLE_QUERY_REWRITE or not history:
        return question

    recent = history[-6:]
    history_lines = []
    for msg in recent:
        content = (msg.content or "").strip()
        if not content:
            continue
        role_label = "用户" if msg.role == "user" else "助手"
        history_lines.append(f"{role_label}：{content[:400]}")
    if not history_lines:
        return question

    rewrite_messages = [
        {
            "role": "system",
            "content": (
                "你是检索查询改写助手。请结合对话历史，把用户当前问题改写成一个"
                "语义完整、可独立检索的中文问题（补全代词、省略的主语与上下文信息）。"
                "只输出改写后的问题本身，不要解释，不要加引号。若当前问题已足够完整，原样输出。"
            ),
        },
        {
            "role": "user",
            "content": (
                "【对话历史】\n" + "\n".join(history_lines)
                + "\n\n【当前问题】\n" + question
                + "\n\n改写后的独立问题："
            ),
        },
    ]
    try:
        response = await config.client.chat.completions.create(
            model=config.MODEL,
            messages=rewrite_messages,
            temperature=0,
            max_tokens=128,
        )
        rewritten = (response.choices[0].message.content or "").strip().strip('"').strip("'").strip()
        if 0 < len(rewritten) <= 300:
            return rewritten
    except Exception as e:
        print(f"[Query改写] 失败，降级使用原问题: {e}")
    return question


# ==================== 混合检索（向量 + 关键词） ====================

_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_+#.-]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_STOP_CHARS = set("的了是在和与及或对有这那吗呢啊呀吧被把不也都就要会能可而且但并如若因为所以中上下里个之其以及为以于着过地得")
_STOP_BIGRAMS = {
    "什么", "怎么", "如何", "这个", "那个", "一下", "可以", "是否", "请问", "我们",
    "你们", "它们", "以及", "但是", "因为", "所以", "如果", "就是", "还是", "没有",
    "不是", "关于", "对于", "通过", "进行", "需要", "能够", "哪些", "有没", "有什",
}


def extract_keywords(text: str, limit: int = 16) -> list[str]:
    """轻量关键词抽取：英文/数字词 + 中文二元组（无需中文分词依赖）"""
    text = text or ""
    keywords: list[str] = []
    seen: set[str] = set()

    def add(kw: str):
        kw = kw.strip().lower()
        if not kw or kw in seen:
            return
        seen.add(kw)
        keywords.append(kw)

    for word in _ASCII_WORD_RE.findall(text):
        add(word)

    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            if run not in _STOP_CHARS:
                add(run)
            continue
        for i in range(len(run) - 1):
            bigram = run[i:i + 2]
            if bigram in _STOP_BIGRAMS:
                continue
            if bigram[0] in _STOP_CHARS and bigram[1] in _STOP_CHARS:
                continue
            add(bigram)

    return keywords[:limit]


def _vector_candidates(db: Session, query_vector: list[float], limit: int = None):
    distance = models.DocumentChunk.embedding.cosine_distance(query_vector)
    max_distance = max(0.0, 1.0 - config.RETRIEVAL_MIN_SIMILARITY)
    return (
        db.query(models.DocumentChunk)
        .filter(distance <= max_distance)
        .order_by(distance)
        .limit(limit or config.VECTOR_CANDIDATE_LIMIT)
        .all()
    )


def _lexical_candidates(db: Session, query_text: str, limit: int = None):
    keywords = extract_keywords(query_text)
    if not keywords:
        return []
    conditions = []
    for kw in keywords:
        escaped = kw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        conditions.append(models.DocumentChunk.content.ilike(f"%{escaped}%", escape="\\"))
    limit = limit or config.LEXICAL_CANDIDATE_LIMIT
    rows = (
        db.query(models.DocumentChunk)
        .filter(or_(*conditions))
        .limit(limit * 4)
        .all()
    )
    scored = []
    for chunk in rows:
        content_lower = (chunk.content or "").lower()
        score = sum(1 for kw in keywords if kw in content_lower)
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:limit]]


def _sync_hybrid_candidates(db: Session, query_vector: list[float], query_text: str):
    return (
        _vector_candidates(db, query_vector),
        _lexical_candidates(db, query_text),
    )


def fuse_candidates(vector_chunks: list, lexical_chunks: list, k: int = 60) -> list:
    """RRF（Reciprocal Rank Fusion）融合两路召回结果"""
    scores: dict[int, float] = {}
    chunk_map: dict[int, models.DocumentChunk] = {}
    for rank, chunk in enumerate(vector_chunks, start=1):
        chunk_map[chunk.id] = chunk
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
    for rank, chunk in enumerate(lexical_chunks, start=1):
        chunk_map[chunk.id] = chunk
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(chunk_map.values(), key=lambda c: scores.get(c.id, 0.0), reverse=True)
    return ordered[:config.RERANK_CANDIDATES]


# ==================== Rerank ====================

_rerank_failed_until = 0.0
_RERANK_COOLDOWN_SECONDS = 60.0


async def rerank_chunks(query: str, chunks: list, top_k: int) -> list:
    """调用 rerank 模型精排；未开启、无 key 或失败时降级为融合排序（失败后冷却 60s）"""
    global _rerank_failed_until

    if not chunks:
        return []
    if not config.ENABLE_RERANK or not config.RERANK_API_KEY:
        return chunks[:top_k]
    if time.monotonic() < _rerank_failed_until:
        return chunks[:top_k]

    payload = {
        "model": config.RERANK_MODEL,
        "query": query,
        "documents": [chunk.content for chunk in chunks],
        "top_n": min(top_k, len(chunks)),
        "return_documents": False,
    }
    try:
        async with httpx.AsyncClient(timeout=config.RERANK_TIMEOUT) as http:
            resp = await http.post(
                f"{config.RERANK_BASE_URL.rstrip('/')}/rerank",
                headers={
                    "Authorization": f"Bearer {config.RERANK_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        results = data.get("results") or []
        ranked = sorted(results, key=lambda r: r.get("relevance_score", 0), reverse=True)
        out = []
        for item in ranked:
            idx = item.get("index")
            if isinstance(idx, int) and 0 <= idx < len(chunks):
                out.append(chunks[idx])
        if out:
            return out[:top_k]
        return chunks[:top_k]
    except Exception as e:
        _rerank_failed_until = time.monotonic() + _RERANK_COOLDOWN_SECONDS
        print(f"[Rerank] 调用失败，降级为融合排序（{int(_RERANK_COOLDOWN_SECONDS)}s 后重试）: {e}")
        return chunks[:top_k]


# ==================== 对外统一检索入口 ====================

async def retrieve_for_chat(db: Session, query_text: str, top_k: int = None) -> list:
    """混合召回 + RRF 融合 + Rerank，返回按相关性排序的知识库切片"""
    top_k = top_k or config.RETRIEVAL_TOP_K
    query_text = (query_text or "").strip()
    if not query_text:
        return []

    query_vector = await create_query_embedding(query_text)
    vector_chunks, lexical_chunks = await run_in_threadpool(
        _sync_hybrid_candidates, db, query_vector, query_text
    )
    fused = fuse_candidates(vector_chunks, lexical_chunks)
    if not fused:
        return []
    return await rerank_chunks(query_text, fused, top_k)
