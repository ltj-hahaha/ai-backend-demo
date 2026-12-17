import os
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


# ==================== 模型与 API ====================
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL = os.getenv("MODEL", "deepseek-chat")

EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# 计费单价（元/千 token）
PRICE_INPUT_PER_1K = float(os.getenv("PRICE_INPUT_PER_1K", "0.002"))
PRICE_OUTPUT_PER_1K = float(os.getenv("PRICE_OUTPUT_PER_1K", "0.008"))

# ==================== 检索配置 ====================
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "3"))
RETRIEVAL_MIN_SIMILARITY = float(os.getenv("RETRIEVAL_MIN_SIMILARITY", "0.35"))
VECTOR_CANDIDATE_LIMIT = int(os.getenv("VECTOR_CANDIDATE_LIMIT", "12"))
LEXICAL_CANDIDATE_LIMIT = int(os.getenv("LEXICAL_CANDIDATE_LIMIT", "8"))
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "8"))

# Query 改写（多轮指代消解）
ENABLE_QUERY_REWRITE = _env_bool("ENABLE_QUERY_REWRITE", True)

# Rerank（默认复用 SiliconFlow 的 embedding key，可用 RERANK_API_KEY 单独覆盖）
ENABLE_RERANK = _env_bool("ENABLE_RERANK", True)
RERANK_API_KEY = os.getenv("RERANK_API_KEY") or EMBEDDING_API_KEY
RERANK_BASE_URL = os.getenv("RERANK_BASE_URL", "https://api.siliconflow.cn/v1")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_TIMEOUT = float(os.getenv("RERANK_TIMEOUT", "10"))

# ==================== Agent 配置 ====================
AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "5"))
DEFAULT_CHAT_MODE = os.getenv("DEFAULT_CHAT_MODE", "agent")
# 用户未指定城市时，get_weather 使用的默认城市
DEFAULT_WEATHER_CITY = os.getenv("DEFAULT_WEATHER_CITY", "北京")

# ==================== 客户端 ====================
client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
embedding_client = AsyncOpenAI(api_key=EMBEDDING_API_KEY, base_url=EMBEDDING_BASE_URL)
