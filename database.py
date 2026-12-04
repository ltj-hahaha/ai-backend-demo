from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import os
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# 从环境变量中读取 Neon 提供的连接字符串
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL")

# 如果读取不到，可以加一个后备检查（可选）
if not SQLALCHEMY_DATABASE_URL:
    raise ValueError("未在 .env 文件中找到 DATABASE_URL 环境变量")

# 创建数据库引擎
engine = create_engine(SQLALCHEMY_DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()