import ast
import math
from datetime import datetime, timezone

import httpx


# ==================== 工具定义（OpenAI Function Calling 格式） ====================

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "检索用户上传的知识库文档，返回与查询最相关的文档片段及来源文件、页码。"
                "当问题涉及知识库内容、文档细节或需要事实依据时必须调用此工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "用于检索的问题或关键词，应尽量完整、明确",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回片段数量，默认 3，范围 1-10",
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式，支持 + - * / // % ** 括号，以及 sqrt/abs/round/min/max/floor/ceil/log/sin/cos/tan 等函数",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，例如 (1 + 2) * 3 或 sqrt(16)",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前本地日期时间与 UTC 时间",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气（天气状况、气温、体感温度、相对湿度、风速），数据来自 Open-Meteo",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如 北京、上海、东京；用户未指定城市时可省略，将使用默认城市",
                    },
                },
                "required": [],
            },
        },
    },
]


# ==================== 安全计算器（AST 白名单求值，禁止执行任意代码） ====================

_ALLOWED_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}
_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pow": pow,
}


def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("仅支持数字")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e12):
            raise ValueError("幂运算超出范围")
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _ALLOWED_FUNCS
        and not node.keywords
    ):
        args = [_eval_node(arg) for arg in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    raise ValueError("包含不支持的表达式语法")


def evaluate_expression(expression: str):
    if not expression or len(expression) > 200:
        raise ValueError("表达式为空或过长")
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body)


def current_time_text() -> str:
    local = datetime.now().astimezone()
    utc = datetime.now(timezone.utc)
    return (
        f"当前本地时间：{local.strftime('%Y-%m-%d %H:%M:%S')}（{local.tzname() or '本地时区'}，UTC{local.strftime('%z')}）；"
        f"UTC 时间：{utc.strftime('%Y-%m-%d %H:%M:%S')}"
    )


# ==================== 实时天气（Open-Meteo，免费且无需 API Key） ====================

_WEATHER_CODES = {
    0: "晴",
    1: "基本晴朗",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "雾凇",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "大毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "小阵雨",
    81: "阵雨",
    82: "强阵雨",
    85: "小阵雪",
    86: "强阵雪",
    95: "雷暴",
    96: "雷暴伴小冰雹",
    99: "雷暴伴大冰雹",
}


def _weather_code_text(code) -> str:
    try:
        return _WEATHER_CODES.get(int(code), "未知天气")
    except (TypeError, ValueError):
        return "未知天气"


async def get_weather(city: str) -> str:
    """查询城市实时天气：先通过 Open-Meteo 地理编码获取经纬度，再获取当前天气"""
    city = (city or "").strip()
    if not city:
        raise ValueError("缺少城市名称")
    async with httpx.AsyncClient(timeout=10.0) as client:
        geo_resp = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "zh", "format": "json"},
        )
        geo_resp.raise_for_status()
        geo_results = (geo_resp.json().get("results") or [])
        if not geo_results:
            return f"未找到城市「{city}」的地理位置信息，请尝试更明确的城市名（例如“北京”）。"
        loc = geo_results[0]
        latitude = loc.get("latitude")
        longitude = loc.get("longitude")
        place_name = loc.get("name") or city
        country = loc.get("country") or ""

        forecast_resp = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
        )
        forecast_resp.raise_for_status()
        current = forecast_resp.json().get("current") or {}

    temperature = current.get("temperature_2m")
    feels_like = current.get("apparent_temperature")
    humidity = current.get("relative_humidity_2m")
    wind_speed = current.get("wind_speed_10m")
    description = _weather_code_text(current.get("weather_code"))
    location_label = f"{place_name}（{country}）" if country else place_name
    updated_at = current.get("time") or "刚刚"
    return (
        f"{location_label}当前天气：{description}，气温 {temperature}°C（体感 {feels_like}°C），"
        f"相对湿度 {humidity}%，风速 {wind_speed} km/h（数据来源：Open-Meteo，观测时间 {updated_at}）。"
    )
