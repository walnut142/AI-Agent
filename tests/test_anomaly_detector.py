# tests/test_anomaly_detector.py - 异常检测单元测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import pandas as pd
from anomaly_detector import AnomalyDetector, run_anomaly_detection


class TestAnomalyDetector:
    """异常检测器核心逻辑测试。"""

    def test_detects_missing_values(self, sample_df):
        result = run_anomaly_detection(sample_df)
        missing = [a for a in result.anomalies if a.anomaly_type == "missing"]
        assert len(missing) >= 2  # age, salary, name 有缺失
        columns_with_missing = {a.column for a in missing}
        assert "age" in columns_with_missing
        assert "salary" in columns_with_missing

    def test_detects_duplicates(self, sample_df):
        result = run_anomaly_detection(sample_df)
        dups = [a for a in result.anomalies if a.anomaly_type == "duplicate"]
        assert len(dups) >= 1
        assert dups[0].affected_rows >= 4  # 注入了2行重复，4行受影响（keep=False）

    def test_detects_outliers(self, sample_df):
        result = run_anomaly_detection(sample_df)
        outliers = [a for a in result.anomalies if a.anomaly_type == "outlier"]
        outlier_cols = {a.column for a in outliers}
        assert "salary" in outlier_cols  # salary 有 999999 离群点

    def test_detects_format_issues(self, sample_df):
        result = run_anomaly_detection(sample_df)
        fmt = [a for a in result.anomalies if a.anomaly_type == "format"]
        # department 列有空格变体
        dept_fmts = [a for a in fmt if a.column == "department"]
        assert len(dept_fmts) >= 1

    def test_clean_data_no_anomalies(self):
        """干净数据不应触发异常。"""
        df = pd.DataFrame({
            "a": list(range(200)),
            "b": [f"cat_{i % 20}" for i in range(200)],
        })
        result = run_anomaly_detection(df)
        # 不应有高严重度异常
        assert result.high_severity_count == 0

    def test_to_dataframe(self, sample_df):
        result = run_anomaly_detection(sample_df)
        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert "类型" in df.columns
        assert "严重程度" in df.columns

    def test_to_markdown(self, sample_df):
        result = run_anomaly_detection(sample_df)
        md = result.to_markdown()
        assert "### 异常检测结果" in md
        assert "高严重度" in md or "中严重度" in md or "低严重度" in md

    def test_numeric_df_outliers(self, numeric_df):
        """注入极端值后应被检测到。"""
        df = numeric_df.copy()
        df.loc[0, "x"] = 100.0  # 极端值
        result = run_anomaly_detection(df)
        outliers = [a for a in result.anomalies if a.anomaly_type == "outlier"]
        outlier_cols = {a.column for a in outliers}
        assert "x" in outlier_cols
