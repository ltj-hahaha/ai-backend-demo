from sqlalchemy import Column, Integer, String, Text, BigInteger
from pydantic import BaseModel
from database import Base
from pgvector.sqlalchemy import Vector

class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(Integer, primary_key=True, index=True)
    user_message = Column(String, index=True)
    ai_response = Column(String, default="")

class ConversationCreate(BaseModel):
    user_message: str
    ai_response: str = ""

# 增加这个响应模型，带上 id
class ConversationResponse(ConversationCreate):
    id: int
    class Config:
        from_attributes = True

        # 👇 新增：存储文档切片的表
class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)  # 👈 新增：记录文件名
    content = Column(String) 
    embedding = Column(Vector(1024))
    page = Column(Integer, nullable=True)  # 👈 新增：来源页码（PDF 有效，txt 为 None）


class ChatSession(Base):
    """服务端会话存储：与前端会话结构保持一致，支持多端同步"""
    __tablename__ = "chat_sessions"

    id = Column(String, primary_key=True, index=True)  # 前端生成的会话 UUID
    title = Column(String, default="新对话")
    messages = Column(Text, default="[]", nullable=False)  # JSON 字符串
    created_at = Column(BigInteger, default=0)  # 毫秒时间戳
    updated_at = Column(BigInteger, default=0, index=True)


class Feedback(Base):
    """回答反馈（👍 / 👎），用于后续评测与质量改进"""
    __tablename__ = "feedbacks"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(String, default="", index=True)
    question = Column(Text, default="")
    answer = Column(Text, default="")
    rating = Column(Integer, nullable=False)  # 1 = 有帮助，-1 = 无帮助
    comment = Column(Text, nullable=True)
    created_at = Column(BigInteger, default=0, index=True)