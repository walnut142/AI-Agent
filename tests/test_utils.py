# tests/test_utils.py - 工具函数单元测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import pandas as pd
from utils import clean_llm_code, get_data_summary, extract_code_blocks, format_error_message


class TestCleanLLMCode:
    """LLM代码清洗函数测试。"""

    def test_removes_markdown_fence(self):
        raw = "```python\ndf = df.dropna()\n```"
        assert clean_llm_code(raw) == "df = df.dropna()"

    def test_removes_language_tag(self):
        raw = "```python\nprint(df.head())\n```"
        result = clean_llm_code(raw)
        assert "python" not in result
        assert "print" in result

    def test_handles_plain_code(self):
        code = "df = df.dropna()"
        assert clean_llm_code(code) == code

    def test_strips_whitespace(self):
        raw = "  \n```python\ndf.mean()\n```\n  "
        assert clean_llm_code(raw) == "df.mean()"


class TestGetDataSummary:
    """数据摘要生成测试。"""

    def test_contains_column_names(self, sample_df):
        summary = get_data_summary(sample_df)
        for col in sample_df.columns:
            assert col in summary

    def test_contains_row_count(self, sample_df):
        summary = get_data_summary(sample_df)
        assert str(len(sample_df)) in summary

    def test_contains_describe(self, sample_df):
        summary = get_data_summary(sample_df)
        assert "mean" in summary or "std" in summary  # describe 输出


class TestExtractCodeBlocks:
    """代码块提取测试。"""

    def test_single_block(self):
        text = "一些文字\n```python\ndf.dropna()\n```\n更多文字"
        blocks = extract_code_blocks(text)
        assert len(blocks) == 1
        assert "df.dropna()" in blocks[0]

    def test_multiple_blocks(self):
        text = "```python\nimport pandas\n```\n中间文字\n```python\ndf.head()\n```"
        blocks = extract_code_blocks(text)
        assert len(blocks) == 2

    def test_no_blocks(self):
        text = "这是一段普通文字，没有代码"
        blocks = extract_code_blocks(text)
        assert len(blocks) == 0


class TestFormatErrorMessage:
    """错误信息格式化测试。"""

    def test_includes_error_type(self):
        try:
            raise ValueError("test error")
        except ValueError as e:
            msg = format_error_message(e, "x = int('abc')")
            assert "ValueError" in msg
            assert "test error" in msg
            assert "x = int('abc')" in msg
