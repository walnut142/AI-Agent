# 工具函数模块
# 提供数据处理、代码清洗等通用工具函数

import io
import re
import pandas as pd
from typing import Tuple, Optional


def load_data(uploaded_file) -> Optional[pd.DataFrame]:
    """
    根据文件类型加载数据，支持CSV和Excel格式。

    Args:
        uploaded_file: Streamlit上传的文件对象

    Returns:
        pd.DataFrame: 加载的数据框，失败时返回None
    """
    try:
        file_name = uploaded_file.name.lower()
        if file_name.endswith(".csv"):
            # 尝试多种编码读取CSV
            for encoding in ["utf-8", "gbk", "gb2312", "latin1"]:
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding=encoding)
                    if len(df.columns) > 1:  # 至少2列才算解码正确
                        return df
                except (UnicodeDecodeError, pd.errors.ParserError):
                    continue
            return None
        elif file_name.endswith((".xlsx", ".xls")):
            uploaded_file.seek(0)
            return pd.read_excel(uploaded_file)
        else:
            return None
    except Exception as e:
        print(f"加载数据失败: {e}")
        return None


def get_data_summary(df: pd.DataFrame) -> str:
    """
    生成数据框的结构摘要，供LLM理解数据上下文。

    Args:
        df: 数据框

    Returns:
        str: 包含列名、类型、前5行等信息的文本描述
    """
    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()

    summary = f"""=== 数据集基本信息 ===
总行数: {len(df)}
总列数: {len(df.columns)}

=== 列信息 ===
{info_str}

=== 前5行数据 ===
{df.head().to_string()}

=== 数值列统计 ===
{df.describe().to_string()}

=== 各列空值数量 ===
{df.isnull().sum().to_string()}
"""
    return summary


def clean_llm_code(raw_code: str) -> str:
    """
    清洗LLM返回的代码文本：
    1. 去除markdown标记
    2. 替换中文全角标点为英文半角标点（防止AST解析失败）
    """
    # 去除 markdown 代码块标记
    code = raw_code.strip()
    code = re.sub(r"^```python\s*", "", code, flags=re.MULTILINE)
    code = re.sub(r"^```\s*$", "", code, flags=re.MULTILINE)
    code = code.strip()

    # 替换中文全角标点为英文半角（LLM 常见错误）
    punct_map = {
        "：": ":",
        "（": "(",
        "）": ")",
        "，": ",",
        "；": ";",
        "【": "[",
        "】": "]",
        "＝": "=",
        "＞": ">",
        "＜": "<",
        "！": "!=",
        "‘": "'",
        "’": "'",
        "“": '"',   # 左双引号
        "”": '"',   # 右双引号
    }
    for cn, en in punct_map.items():
        code = code.replace(cn, en)

    return code


def format_error_message(error: Exception, code: str) -> str:
    """
    格式化错误信息，供LLM分析和修正。

    Args:
        error: 异常对象
        code: 执行出错的代码

    Returns:
        str: 格式化的错误描述
    """
    return f"""执行出错:
错误类型: {type(error).__name__}
错误信息: {str(error)}
出错代码:
```python
{code}
```
请分析错误原因并返回修正后的完整代码。"""


def extract_code_blocks(text: str) -> list:
    """
    从LLM回复中提取所有Python代码块。

    Args:
        text: LLM回复文本

    Returns:
        list: 提取到的代码块列表
    """
    pattern = r"```python\s*(.*?)```"
    blocks = re.findall(pattern, text, re.DOTALL)
    return [b.strip() for b in blocks if b.strip()]
