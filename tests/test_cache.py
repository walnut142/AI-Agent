# tests/test_cache.py - 代码缓存模块单元测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import time
import pandas as pd
from cache_manager import CodeCache


class TestCodeCache:
    """代码缓存管理器测试。"""

    def test_miss_then_hit(self, sample_df, tmp_path):
        cache = CodeCache(cache_dir=str(tmp_path), ttl_seconds=3600)
        instruction = "删除空值"

        # 第一次查询，缓存未命中
        result = cache.get(instruction, sample_df)
        assert result is None

        # 写入缓存
        code = "df = df.dropna()"
        cache.put(instruction, sample_df, code)

        # 第二次查询，缓存命中
        result = cache.get(instruction, sample_df)
        assert result == code

    def test_different_instruction_different_cache(self, sample_df, tmp_path):
        cache = CodeCache(cache_dir=str(tmp_path))
        cache.put("删除空值", sample_df, "df = df.dropna()")
        cache.put("计算平均值", sample_df, "df.mean()")

        assert cache.get("删除空值", sample_df) == "df = df.dropna()"
        assert cache.get("计算平均值", sample_df) == "df.mean()"

    def test_different_data_different_cache(self, tmp_path):
        cache = CodeCache(cache_dir=str(tmp_path))
        df1 = pd.DataFrame({"a": [1, 2, 3]})
        df2 = pd.DataFrame({"x": [10, 20, 30], "y": [1, 2, 3]})

        cache.put("统计", df1, "df.describe()")
        # 不同schema的数据，相同指令应返回None（缓存未命中）
        assert cache.get("统计", df2) is None

    def test_ttl_expiry(self, sample_df, tmp_path):
        cache = CodeCache(cache_dir=str(tmp_path), ttl_seconds=1)
        cache.put("test", sample_df, "code")

        assert cache.get("test", sample_df) == "code"

        time.sleep(1.1)  # 等待过期
        assert cache.get("test", sample_df) is None

    def test_invalidate_specific(self, sample_df, tmp_path):
        cache = CodeCache(cache_dir=str(tmp_path))
        cache.put("task1", sample_df, "code1")
        cache.put("task2", sample_df, "code2")

        cache.invalidate("task1", sample_df)
        assert cache.get("task1", sample_df) is None
        assert cache.get("task2", sample_df) == "code2"

    def test_invalidate_all(self, sample_df, tmp_path):
        cache = CodeCache(cache_dir=str(tmp_path))
        cache.put("task1", sample_df, "code1")
        cache.put("task2", sample_df, "code2")

        cache.invalidate()
        assert cache.get("task1", sample_df) is None
        assert cache.get("task2", sample_df) is None

    def test_stats(self, sample_df, tmp_path):
        cache = CodeCache(cache_dir=str(tmp_path))
        cache.put("task1", sample_df, "code1")
        stats = cache.stats()
        assert stats["memory_entries"] == 1
        assert stats["disk_entries"] == 1

    def test_persistence_across_instances(self, sample_df, tmp_path):
        """磁盘缓存跨实例持久化。"""
        cache1 = CodeCache(cache_dir=str(tmp_path))
        cache1.put("persistent", sample_df, "saved_code")

        # 新实例应能读取磁盘缓存
        cache2 = CodeCache(cache_dir=str(tmp_path))
        assert cache2.get("persistent", sample_df) == "saved_code"
