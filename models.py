from sqlalchemy import Column, Integer, String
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