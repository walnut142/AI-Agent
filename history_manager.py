# 历史对话管理模块
# 支持对话记录的保存、加载、列表展示，实现多轮连续数据处理

import os
import json
import time
from typing import List, Dict, Optional
from pathlib import Path
import config


class _SafeEncoder(json.JSONEncoder):
    """
    安全JSON编码器：自动跳过不可序列化的对象（DataFrame、Figure等）。
    将DataFrame转为行列信息字符串，其他不可序列化对象转为None。
    """
    def default(self, obj):
        import pandas as pd
        if isinstance(obj, pd.DataFrame):
            return f"[DataFrame: {len(obj)}行 × {len(obj.columns)}列]"
        # matplotlib Figure、plotly Figure 等全部跳过
        if hasattr(obj, "savefig") or hasattr(obj, "to_json") or hasattr(obj, "update_layout"):
            return None
        return super().default(obj)


class HistoryManager:
    """
    对话历史管理器。

    功能:
    1. 保存完整的对话记录（用户指令、代码、执行结果、报告）
    2. 加载历史记录继续对话
    3. 列出所有历史会话
    4. 删除历史记录
    """

    def __init__(self, history_dir: str = config.HISTORY_DIR):
        """
        初始化历史管理器。

        Args:
            history_dir: 历史记录存储目录
        """
        self.history_dir = history_dir
        os.makedirs(history_dir, exist_ok=True)

    def save_session(
        self,
        session_id: str,
        messages: List[Dict],
        metadata: Optional[Dict] = None,
    ) -> str:
        """
        保存一个对话会话到JSON文件。

        Args:
            session_id: 会话唯一标识
            messages: 对话消息列表
            metadata: 附加元数据（数据文件名、处理行数等）

        Returns:
            str: 保存的文件路径
        """
        session_data = {
            "session_id": session_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metadata": metadata or {},
            "messages": messages,
        }

        file_path = os.path.join(self.history_dir, f"{session_id}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2, cls=_SafeEncoder)

        return file_path

    def load_session(self, session_id: str) -> Optional[Dict]:
        """
        加载指定会话的历史记录。

        Args:
            session_id: 会话唯一标识

        Returns:
            dict: 会话数据，不存在时返回None
        """
        file_path = os.path.join(self.history_dir, f"{session_id}.json")
        if not os.path.exists(file_path):
            return None

        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_sessions(self) -> List[Dict]:
        """
        列出所有历史会话，按更新时间倒序排列。

        Returns:
            list: 包含会话摘要信息的列表
        """
        sessions = []
        for file_name in os.listdir(self.history_dir):
            if file_name.endswith(".json"):
                file_path = os.path.join(self.history_dir, file_name)
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    sessions.append({
                        "session_id": data.get("session_id", file_name.replace(".json", "")),
                        "created_at": data.get("created_at", ""),
                        "updated_at": data.get("updated_at", ""),
                        "metadata": data.get("metadata", {}),
                        "message_count": len(data.get("messages", [])),
                    })
                except (json.JSONDecodeError, KeyError):
                    continue

        # 按更新时间倒序
        sessions.sort(key=lambda x: x["updated_at"], reverse=True)
        return sessions

    def delete_session(self, session_id: str) -> bool:
        """
        删除指定会话的历史记录。

        Args:
            session_id: 会话唯一标识

        Returns:
            bool: 是否删除成功
        """
        file_path = os.path.join(self.history_dir, f"{session_id}.json")
        if os.path.exists(file_path):
            os.remove(file_path)
            return True
        return False

    def append_message(self, session_id: str, message: Dict) -> bool:
        """
        向已有会话追加一条消息。

        Args:
            session_id: 会话唯一标识
            message: 要追加的消息字典

        Returns:
            bool: 是否追加成功
        """
        session_data = self.load_session(session_id)
        if not session_data:
            return False

        session_data["messages"].append(message)
        session_data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        self.save_session(
            session_id,
            session_data["messages"],
            session_data.get("metadata"),
        )
        return True
