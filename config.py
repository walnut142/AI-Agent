# 数据处理自动化AI Agent - 配置文件（完整版）
# 从 .env 文件或环境变量读取配置

import os
from dotenv import load_dotenv

load_dotenv()

# DeepSeek API 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

# 代码执行沙箱配置
MAX_EXECUTION_TIME = 30
MAX_CODE_RETRIES = 3
ALLOWED_MODULES = [
    "pandas", "numpy", "matplotlib", "seaborn", "plotly",
    "math", "datetime", "collections", "re", "json", "io",
    "statistics", "itertools", "functools", "operator",
]
BLOCKED_KEYWORDS = [
    "exec(", "eval(", "__import__", "subprocess",
    "os.system", "shutil", "open(", "write(",
    "input(", "breakpoint()", "compile(", "globals(",
    "locals(", "getattr(", "setattr(", "delattr(",
    "__subclasses__", "__builtins__", "__loader__",
    "ctypes", "importlib", "socket", "http",
]

# AST 安全审计配置
MAX_AST_DEPTH = 20
MAX_LOOP_COUNT = 100000
MAX_FUNCTION_CALLS = 500
BLOCKED_FUNCTION_NAMES = [
    "exec", "eval", "compile", "__import__",
    "system", "popen", "spawn", "remove", "unlink",
    "rmdir", "rename", "chmod", "chown", "kill",
    "fork", "pipe", "open", "write", "read",
]
BLOCKED_ATTRIBUTE_NAMES = [
    "__subclasses__", "__bases__", "__code__", "__globals__",
    "__builtins__", "__loader__", "__spec__", "__file__",
    "__class__", "__mro__", "func_code", "gi_frame",
    "cr_frame", "f_locals", "f_globals", "tb_frame",
]

# Streamlit 界面配置
APP_TITLE = "数据处理自动化 AI Agent"
APP_ICON = "🤖"
MAX_UPLOAD_SIZE_MB = 200
HISTORY_DIR = "chat_history"

# 报告生成配置
FIGURE_DPI = 150
FIGURE_SIZE = (10, 6)

# RAG 知识库配置
RAG_KNOWLEDGE_DIR = "knowledge_base"
RAG_TOP_K = 3
RAG_SIMILARITY_THRESHOLD = 0.3

# 异常检测配置
ANOMALY_IQR_FACTOR = 1.5
ANOMALY_ZSCORE_THRESHOLD = 3.0
ANOMALY_MAX_DISPLAY = 50

# 代码缓存配置
CACHE_DIR = ".cache"
CACHE_TTL_SECONDS = 3600          # 缓存有效期（秒）

# 数据库配置（也可通过 .env 或界面设置）
DB_TYPE = os.getenv("DB_TYPE", "")          # mysql / postgresql
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "")

# 用户认证配置
USERS_FILE = "users.json"
USER_DATA_ROOT = "user_data"
DEFAULT_ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
