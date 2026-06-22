# tests/test_exporter.py - 导出模块单元测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import zipfile
import io
import pandas as pd
import matplotlib.pyplot as plt
from exporter import DataExporter, create_download_zip


class TestDataExporter:
    """导出打包器测试。"""

    def test_creates_valid_zip(self, sample_df):
        exporter = DataExporter()
        zip_bytes = exporter.create_export_zip(sample_df)
        assert len(zip_bytes) > 0
        # 验证是有效ZIP
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        names = zf.namelist()
        assert any("data/" in n for n in names)
        assert any("summary.txt" in n for n in names)

    def test_csv_in_zip(self, sample_df):
        exporter = DataExporter()
        zip_bytes = exporter.create_export_zip(sample_df)
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        csv_files = [n for n in zf.namelist() if n.endswith(".csv")]
        assert len(csv_files) >= 1

    def test_excel_in_zip(self, sample_df):
        exporter = DataExporter()
        zip_bytes = exporter.create_export_zip(sample_df)
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        xlsx_files = [n for n in zf.namelist() if n.endswith(".xlsx")]
        assert len(xlsx_files) >= 1

    def test_report_in_zip(self, sample_df):
        exporter = DataExporter()
        report = "### 测试报告\n这是测试内容"
        zip_bytes = exporter.create_export_zip(sample_df, report=report)
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        report_files = [n for n in zf.namelist() if "report" in n.lower()]
        assert len(report_files) >= 2  # MD + HTML

    def test_figures_in_zip(self, sample_df):
        exporter = DataExporter()
        # 创建一个测试图表
        fig, ax = plt.subplots()
        ax.bar(["A", "B", "C"], [1, 2, 3])
        zip_bytes = exporter.create_export_zip(sample_df, figures=[fig])
        plt.close(fig)
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        chart_files = [n for n in zf.namelist() if n.endswith(".png")]
        assert len(chart_files) >= 1

    def test_history_in_zip(self, sample_df):
        exporter = DataExporter()
        history = [{"role": "user", "content": "test"}, {"role": "assistant", "content": "ok"}]
        zip_bytes = exporter.create_export_zip(sample_df, history=history)
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        hist_files = [n for n in zf.namelist() if "history" in n]
        assert len(hist_files) >= 1

    def test_convenience_function(self, sample_df):
        zip_bytes = create_download_zip(sample_df, report="test report")
        assert len(zip_bytes) > 0
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        assert len(zf.namelist()) > 0


class TestHTMLConversion:
    """Markdown转HTML测试。"""

    def test_heading_conversion(self):
        exporter = DataExporter()
        html = exporter._markdown_to_html("# 标题\n## 二级标题\n### 三级标题", "test")
        assert "<h1>" in html
        assert "<h2>" in html
        assert "<h3>" in html

    def test_bold_conversion(self):
        exporter = DataExporter()
        html = exporter._markdown_to_html("**加粗文字**", "test")
        assert "<strong>" in html

    def test_code_block_conversion(self):
        exporter = DataExporter()
        html = exporter._markdown_to_html("```python\nprint('hello')\n```", "test")
        assert "<pre>" in html
