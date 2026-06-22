# conftest.py - pytest 全局 fixtures
# 供所有测试模块共享的测试数据和工具

import sys
import os
import pytest
import pandas as pd
import numpy as np

# 将项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def sample_df():
    """标准测试数据框（含空值、重复、离群点、格式异常）。"""
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "id": list(range(1, n + 1)),
        "name": [f"用户{i}" for i in range(1, n + 1)],
        "age": np.random.randint(18, 70, size=n).astype(float),
        "salary": np.random.normal(10000, 3000, size=n).round(2),
        "department": np.random.choice(["技术部", "市场部", "财务部", "人事部"], size=n),
        "join_date": pd.date_range("2020-01-01", periods=n, freq="D").astype(str),
    })
    # 注入缺失值
    df.loc[5, "age"] = np.nan
    df.loc[10, "salary"] = np.nan
    df.loc[15, "name"] = np.nan
    # 注入重复行
    df.loc[n] = df.loc[0]
    df.loc[n + 1] = df.loc[1]
    # 注入离群点
    df.loc[20, "salary"] = 999999.0
    df.loc[21, "age"] = 150.0
    # 注入格式异常（空格变体）
    df.loc[30, "department"] = "技术部 "
    df.loc[31, "department"] = " 技术部"
    return df


@pytest.fixture
def numeric_df():
    """纯数值测试数据框（用于相关性、统计分析测试）。"""
    np.random.seed(123)
    n = 200
    x = np.random.randn(n)
    return pd.DataFrame({
        "x": x,
        "y": 2 * x + np.random.randn(n) * 0.5,
        "z": np.random.randn(n),
        "category": np.random.choice(["A", "B", "C"], size=n),
    })


@pytest.fixture
def sales_df():
    """销售数据测试框（用于业务场景测试）。"""
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=30, freq="D").astype(str),
        "product": np.random.choice(["产品A", "产品B", "产品C"], size=30),
        "amount": np.random.randint(100, 5000, size=30).astype(float),
        "quantity": np.random.randint(1, 50, size=30),
        "region": np.random.choice(["华东", "华南", "华北"], size=30),
    })
