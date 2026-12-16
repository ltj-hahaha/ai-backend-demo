from fastapi import FastAPI, Depends, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter

import io
import os
import json
import traceback
from pypdf import PdfReader
from sqlalchemy import inspect, text

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError, APITimeoutError, BadRequestError
from pydantic import BaseModel

# 👇 新增：错误重试（指数退避）
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import models
from database import engine, get_db

# 1. 初始化数据库表
models.Base.metadata.create_all(bind=engine)
# 顶部（只需一次）
PRICE_INPUT_PER_1K = 0.002    # 输入单价，元/千 token
PRICE_OUTPUT_PER_1K = 0.008   # 输出单价，元/千 token
# 轻量自动迁移
inspector = inspect(engine)
if "document_chunks" in inspector.get_table_names():
    existing_cols = [c["name"] for c in inspector.get_columns("document_chunks")]
    if "page" not in existing_cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE document_chunks ADD COLUMN page INTEGER"))

# 2. 初始化 FastAPI
app = FastAPI(title="AI Backend", version="0.1.0")

# 3. CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 4. 环境变量与客户端
load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
model_name = os.getenv("MODEL", "deepseek-chat")

embedding_client = OpenAI(
    api_key=os.getenv("EMBEDDING_API_KEY"),
    base_url="https://api.siliconflow.cn/v1"
)


@app.get("/")
async def root():
    return {"message": "Hello AI"}


# ==================== 基础 CRUD ====================

@app.post("/conversations", response_model=models.ConversationResponse)
def create_conversation(item: models.ConversationCreate, db: Session = Depends(get_db)):
    db_item = models.Conversation(user_message=item.user_message, ai_response=item.ai_response)
    db.add(db_item)
    db.commit()
    db.refresh(db_item)
    return db_item


@app.get("/conversations", response_model=List[models.ConversationResponse])
def read_conversations(skip: int = 0, limit: int = 10, db: Session = Depends(get_db)):
    return db.query(models.Conversation).offset(skip).limit(limit).all()


# ==================== AI 核心接口 ====================

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# 👇 新增：仅对「建立流」这一步做指数退避重试（流一旦开始输出就不能再重试，否则会重复吐字）
@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    wait=wait_exponential(multiplier=1, min=2, max=30),   # 2s → 4s → 8s → 16s
    stop=stop_after_attempt(4),
    before_sleep=lambda rs: print(f"⚠️ 请求失败，正在第 {rs.attempt_number} 次重试..."),
)
def create_chat_stream(messages: list, use_usage: bool = True):
    kwargs = dict(model=model_name, messages=messages, stream=True)
    if use_usage:
        # OpenAI 官方：开启后最后一个 chunk 会携带 usage
        kwargs["stream_options"] = {"include_usage": True}
    return client.chat.completions.create(**kwargs)


def estimate_tokens(messages: list, response_text: str):
    """兼容接口不返回 usage 时的兜底估算（cl100k_base 对中文会偏多，仅供近似计费）"""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        prompt_tokens = sum(len(enc.encode(m["content"])) for m in messages)
        completion_tokens = len(enc.encode(response_text))
        return prompt_tokens, completion_tokens, prompt_tokens + completion_tokens
    except Exception:
        return 0, 0, 0


async def generate_ai_response(request: ChatRequest, db: Session):
    user_message = request.message
    full_response = ""

    is_continue = user_message == "[CONTINUE_GENERATION]"

    try:
        # 1. 向量检索
        query_text = request.history[-2].content if is_continue and len(request.history) >= 2 else user_message
        query_response = embedding_client.embeddings.create(
            model="BAAI/bge-m3",
            input=query_text
        )
        query_vector = query_response.data[0].embedding

        # 2. 检索最相似 3 块
        relevant_chunks = db.query(models.DocumentChunk)\
            .order_by(models.DocumentChunk.embedding.cosine_distance(query_vector))\
            .limit(3)\
            .all()

        # 3. 引用信息
        citations = []
        context_parts = []
        for i, chunk in enumerate(relevant_chunks):
            citation_id = i + 1
            context_parts.append(f"[{citation_id}] 来源文件：《{chunk.filename}》\n内容：{chunk.content}")
            citations.append({
                "id": citation_id,
                "filename": chunk.filename,
                "snippet": chunk.content,
                "page": chunk.page
            })

        context = "\n\n".join(context_parts)
        if not context:
            context = "当前知识库为空。"

        # 4. System Prompt
        system_prompt = f"""你是一个资深的全栈工程师。
请严格基于以下【参考资料】来回答用户的问题。
在回答时，如果引用了某段参考资料，请在句子末尾加上对应的标号（如 `[1]`、`[2]`）。
如果参考资料中没有相关信息，请直接回答“根据现有知识库，我无法回答该问题”。

【参考资料】:
{context}
"""
        if is_continue:
            system_prompt += "\n注意：用户要求你【继续生成】。请直接接着你上一句未说完的话继续输出，绝对不要重复已有的内容，也不要加任何开场白，直接输出后续文字。"

        # 5. 组装 messages
        messages = [{"role": "system", "content": system_prompt}]
        recent_history = request.history[-10:]
        for msg in recent_history:
            role = "assistant" if msg.role == "ai" else "user"
            messages.append({"role": role, "content": msg.content})

        if not is_continue:
            messages.append({"role": "user", "content": user_message})
        else:
            messages.append({"role": "user", "content": "请继续，不要重复上文，直接接着写。"})

        # 6. 先推引用帧
        if citations:
            yield sse({"type": "citations", "data": citations})

        # 7. 建立流：优先开启 usage；接口不支持 stream_options 时降级（仅 BadRequest 才降级，连接/限流交给上面的重试）
        try:
            response = create_chat_stream(messages, use_usage=True)
        except BadRequestError:
            print("[提示] 接口不支持 stream_options，降级为无 usage 模式")
            response = create_chat_stream(messages, use_usage=False)

        # 8. 迭代流，收集 usage
        usage = None
        for chunk in response:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
                continue
            content = chunk.choices[0].delta.content
            if content:
                full_response += content
                yield sse({"v": content})

        # 9. 流结束：统计成本并推送给前端
        if usage is not None:
            prompt_tokens = getattr(usage, "prompt_tokens", 0)
            completion_tokens = getattr(usage, "completion_tokens", 0)
            total_tokens = getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
        else:
            prompt_tokens, completion_tokens, total_tokens = estimate_tokens(messages, full_response)

        # generate_ai_response 里，流结束后推送 usage 处
        if total_tokens > 0:
            cost = (
                prompt_tokens / 1000 * PRICE_INPUT_PER_1K
                + completion_tokens / 1000 * PRICE_OUTPUT_PER_1K
            )
            print(f"[计费] 总计={total_tokens} tokens，成本≈¥{cost:.6f}")
            yield sse({
                "type": "usage",
                "data": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "cost": round(cost, 6),  # 👈 前端累计就自动生效
                },
            })

        # 10. 存库
        db_item = models.Conversation(user_message=user_message, ai_response=full_response)
        db.add(db_item)
        db.commit()

        yield "data: [DONE]\n\n"

    except Exception as e:
        traceback.print_exc()
        # 👇 改为推送 error 事件，前端据此显示错误条 + 重试按钮
        yield sse({"type": "error", "data": str(e)})
        yield "data: [DONE]\n\n"


@app.post("/chat")
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    return StreamingResponse(
        generate_ai_response(request, db),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ==================== 文档上传 ====================

@app.post("/upload")
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    try:
        content = await file.read()
        if file.filename.endswith(".pdf"):
            pdf_reader = PdfReader(io.BytesIO(content))
            chunks_with_page = []
            for page_num, page in enumerate(pdf_reader.pages, start=1):
                page_text = page.extract_text() or ""
                if not page_text.strip():
                    continue
                for chunk in text_splitter.split_text(page_text):
                    chunks_with_page.append((chunk, page_num))
        else:
            text = content.decode("utf-8")
            chunks_with_page = [(c, None) for c in text_splitter.split_text(text)]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"文件读取失败: {str(e)}")

    db.query(models.DocumentChunk).filter(models.DocumentChunk.filename == file.filename).delete()
    db.commit()

    print(f"\n========== 接收文件: {file.filename} ==========")

    for i, (chunk, page) in enumerate(chunks_with_page):
        try:
            response = embedding_client.embeddings.create(
                model="BAAI/bge-m3",
                input=chunk
            )
            vector = response.data[0].embedding

            db_chunk = models.DocumentChunk(
                filename=file.filename,
                content=chunk,
                embedding=vector,
                page=page
            )
            db.add(db_chunk)
            db.commit()
            print(f"块 {i+1}/{len(chunks_with_page)} 已存入数据库。")
        except Exception as e:
            db.rollback()
            raise HTTPException(status_code=500, detail=f"向量化失败: {str(e)}")

    return {"status": "success", "filename": file.filename, "chunks_count": len(chunks_with_page)}


@app.get("/documents")
def get_documents(db: Session = Depends(get_db)):
    docs = db.query(models.DocumentChunk.filename).distinct().all()
    return [doc[0] for doc in docs]


@app.delete("/documents/{filename}")
def delete_document(filename: str, db: Session = Depends(get_db)):
    deleted_count = db.query(models.DocumentChunk).filter(models.DocumentChunk.filename == filename).delete()
    db.commit()
    if deleted_count == 0:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"message": f"成功删除文档 {filename} 及其 {deleted_count} 个切片"}
