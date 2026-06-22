# 代码执行缓存模块
# 基于指令哈希 + 数据指纹缓存 LLM 生成的代码，避免重复 API 调用
#
# 缓存策略：
#   key = hash(用户指令 + 数据schema指纹)
#   value = LLM生成的代码 + 上次执行结果摘要
#   TTL: 默认1小时（数据变化后自动失效）
#
# 使用场景：
#   用户上传相同结构的数据，输入相同指令 → 直接返回缓存代码，跳过LLM调用
#   数据schema变化（列名/列数改变）→ 缓存自动失效，重新调用LLM

import os
import json
import hashlib
import time
from typing import Optional, Dict, Tuple
import pandas as pd


class CodeCache:
    """
    LLM代码生成缓存管理器。

    通过指令文本 + 数据schema指纹生成唯一缓存键，
    避免对相同任务重复调用LLM API。
    """

    def __init__(self, cache_dir: str = ".cache", ttl_seconds: int = 3600):
        """
        Args:
            cache_dir: 缓存文件存储目录
            ttl_seconds: 缓存有效期（秒），默认1小时
        """
        self.cache_dir = cache_dir
        self.ttl = ttl_seconds
        os.makedirs(cache_dir, exist_ok=True)
        self._memory_cache: Dict[str, dict] = {}  # 内存缓存层

    def _compute_data_fingerprint(self, df: pd.DataFrame) -> str:
        """
        计算数据框的schema指纹。
        相同结构（列名+类型+行数）的数据产生相同指纹。

        Args:
            df: 数据框

        Returns:
            str: 指纹哈希值（16位）
        """
        schema_str = "|".join(
            f"{col}:{dtype}" for col, dtype in sorted(zip(df.columns, df.dtypes.astype(str)))
        )
        schema_str += f"|rows:{len(df)}"
        return hashlib.md5(schema_str.encode()).hexdigest()[:16]

    def _compute_cache_key(self, instruction: str, data_fingerprint: str) -> str:
        """
        计算缓存键。

        Args:
            instruction: 用户指令
            data_fingerprint: 数据schema指纹

        Returns:
            str: 缓存键（32位哈希）
        """
        combined = f"{instruction.strip().lower()}|{data_fingerprint}"
        return hashlib.sha256(combined.encode()).hexdigest()[:32]

    def get(self, instruction: str, df: pd.DataFrame) -> Optional[str]:
        """
        查询缓存，返回缓存的LLM代码（未命中返回None）。

        Args:
            instruction: 用户指令
            df: 当前数据框

        Returns:
            Optional[str]: 缓存的代码，未命中或过期返回None
        """
        fingerprint = self._compute_data_fingerprint(df)
        cache_key = self._compute_cache_key(instruction, fingerprint)

        # 先查内存缓存
        if cache_key in self._memory_cache:
            entry = self._memory_cache[cache_key]
            if time.time() - entry["timestamp"] < self.ttl:
                return entry["code"]
            else:
                del self._memory_cache[cache_key]

        # 再查磁盘缓存
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    entry = json.load(f)
                if time.time() - entry["timestamp"] < self.ttl:
                    # 回填内存缓存
                    self._memory_cache[cache_key] = entry
                    return entry["code"]
                else:
                    os.remove(cache_file)
            except (json.JSONDecodeError, KeyError):
                os.remove(cache_file)

        return None

    def put(self, instruction: str, df: pd.DataFrame, code: str, metadata: dict = None):
        """
        将LLM生成的代码存入缓存。

        Args:
            instruction: 用户指令
            df: 当前数据框
            code: LLM生成的代码
            metadata: 额外元数据（如LLM回复完整文本）
        """
        fingerprint = self._compute_data_fingerprint(df)
        cache_key = self._compute_cache_key(instruction, fingerprint)

        entry = {
            "instruction": instruction,
            "data_fingerprint": fingerprint,
            "code": code,
            "timestamp": time.time(),
            "metadata": metadata or {},
        }

        # 写入内存
        self._memory_cache[cache_key] = entry

        # 写入磁盘
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)

    def invalidate(self, instruction: str = None, df: pd.DataFrame = None):
        """
        失效缓存。
        指定instruction+df时失效特定条目，否则清空全部。

        Args:
            instruction: 要失效的指令（可选）
            df: 当前数据框（配合instruction使用）
        """
        if instruction and df is not None:
            fingerprint = self._compute_data_fingerprint(df)
            cache_key = self._compute_cache_key(instruction, fingerprint)
            self._memory_cache.pop(cache_key, None)
            cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
            if os.path.exists(cache_file):
                os.remove(cache_file)
        else:
            self._memory_cache.clear()
            for f in os.listdir(self.cache_dir):
                if f.endswith(".json"):
                    os.remove(os.path.join(self.cache_dir, f))

    def stats(self) -> Dict:
        """返回缓存统计信息。"""
        disk_files = [f for f in os.listdir(self.cache_dir) if f.endswith(".json")]
        return {
            "memory_entries": len(self._memory_cache),
            "disk_entries": len(disk_files),
            "ttl_seconds": self.ttl,
        }
