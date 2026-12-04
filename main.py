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
from pypdf import PdfReader # 👈 顶部引入

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

import models
from database import engine, get_db

# 1. 初始化数据库表
models.Base.metadata.create_all(bind=engine)

# 2. 初始化 FastAPI
app = FastAPI(title="AI Backend", version="0.1.0")

# 3. 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 4. 加载环境变量并初始化 AI 客户端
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

# ==================== 基础 CRUD 接口 ====================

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

# 修改数据结构，接收前端传来的历史记录
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []  # 👈 新增：历史记录列表

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

# 👇 这里加入了强大的 RAG 检索逻辑
async def generate_ai_response(request: ChatRequest, db: Session):
    user_message = request.message
    full_response = ""
    try:
        # 1. 把用户的问题向量化
        query_response = embedding_client.embeddings.create(
            model="BAAI/bge-m3",
            input=user_message
        )
        query_vector = query_response.data[0].embedding

        # 2. 去数据库里捞最相似的 3 个文本块
        relevant_chunks = db.query(models.DocumentChunk)\
            .order_by(models.DocumentChunk.embedding.cosine_distance(query_vector))\
            .limit(3)\
            .all()

        # 3. 拼接参考资料
        context = "\n\n".join([chunk.content for chunk in relevant_chunks])
        if not context:
            context = "当前知识库为空，请根据你的通用知识回答。"

        # 4. 组装超级 System Prompt
        system_prompt = f"""你是一个资深的全栈工程师。
请严格基于以下【参考资料】来回答用户的问题。
如果参考资料中没有相关信息，请直接回答“根据现有知识库，我无法回答该问题”，绝不要自己编造。

【参考资料】:
{context}
"""

        # 👇 核心修改：把历史记录拼进 messages 里
        messages = [{"role": "system", "content": system_prompt}]

        # 限制只取最近的 5 轮对话，防止 Token 超限
        recent_history = request.history[-10:]
        for msg in recent_history:
            # 把前端的 'ai' 角色转换成大模型认识的 'assistant'
            role = "assistant" if msg.role == "ai" else "user"
            messages.append({"role": role, "content": msg.content})

        # 最后加上当前用户的最新问题
        messages.append({"role": "user", "content": user_message})

        # 发给大模型
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,  # 👈 使用组装好的包含历史的 messages
            stream=True,
        )

        for chunk in response:
            content = chunk.choices[0].delta.content
            if content:
                full_response += content
                yield sse({"v": content})

        # 存库
        db_item = models.Conversation(user_message=user_message, ai_response=full_response)
        db.add(db_item)
        db.commit()

        yield "data: [DONE]\n\n"

    except Exception as e:
        traceback.print_exc()
        yield sse({"v": f"\n\n**[Error]** {e}"})

@app.post("/chat")
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    return StreamingResponse(
        generate_ai_response(request, db),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

# 👇 加入去重逻辑和 filename 字段
@app.post("/upload")
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    try:
        content = await file.read()
        # 👇 智能判断文件类型
        if file.filename.endswith(".pdf"):
            # 处理 PDF
            pdf_reader = PdfReader(io.BytesIO(content))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        else:
            # 默认处理 txt
            text = content.decode("utf-8")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"文件读取失败: {str(e)}")

    

    # 核心逻辑：先删除同名文件的旧记录（去重）
    db.query(models.DocumentChunk).filter(models.DocumentChunk.filename == file.filename).delete()
    db.commit()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_text(text)

    print(f"\n========== 接收文件: {file.filename} ==========")

    for i, chunk in enumerate(chunks):
        try:
            response = embedding_client.embeddings.create(
                model="BAAI/bge-m3",
                input=chunk
            )
            vector = response.data[0].embedding

            # 写入数据库，带上文件名
            db_chunk = models.DocumentChunk(
                filename=file.filename,
                content=chunk,
                embedding=vector
            )
            db.add(db_chunk)
            db.commit()
            print(f"块 {i+1}/{len(chunks)} 已存入数据库。")

        except Exception as e:
            db.rollback()
            raise HTTPException(status_code=500, detail=f"向量化失败: {str(e)}")

    return {"status": "success", "filename": file.filename, "chunks_count": len(chunks)}

# 👇 新增的接口：查询当前有哪些文档
@app.get("/documents")
def get_documents(db: Session = Depends(get_db)):
    docs = db.query(models.DocumentChunk.filename).distinct().all()
    return [doc[0] for doc in docs]

@app.delete("/documents/{filename}")
def delete_document(filename: str, db: Session = Depends(get_db)):
    # 删除数据库中所有属于该文件名的切片
    deleted_count = db.query(models.DocumentChunk).filter(models.DocumentChunk.filename == filename).delete()
    db.commit()
    if deleted_count == 0:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"message": f"成功删除文档 {filename} 及其 {deleted_count} 个切片"}
