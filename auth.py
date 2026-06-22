# 多用户权限管理 + 数据隔离模块
# 实现用户注册/登录、角色权限控制、用户级数据目录隔离
#
# 权限模型：
#   admin  — 管理员：可管理用户、查看所有数据、执行所有操作
#   analyst — 分析师：可上传/处理数据、执行代码、导出报告
#   viewer  — 查看者：只读，查看已有数据和报告，不能执行代码
#
# 数据隔离：
#   每个用户有独立的数据目录 data/{username}/
#   上传文件、聊天历史、导出文件都在各自目录下
#   admin 可跨用户访问

import os
import json
import hashlib
import secrets
from typing import Optional, Dict, List, Tuple
from datetime import datetime
from dataclasses import dataclass


# ============================================================
# 数据结构
# ============================================================
@dataclass
class User:
    """用户信息。"""
    username: str
    role: str  # admin / analyst / viewer
    created_at: str
    last_login: str = ""
    is_active: bool = True


class AuthManager:
    """
    用户认证与权限管理器。

    用户信息存储在 users.json 中（哈希密码），不依赖外部数据库。
    """

    def __init__(self, users_file: str = "users.json", data_root: str = "user_data"):
        self.users_file = users_file
        self.data_root = data_root
        self._users: Dict[str, dict] = {}
        self._sessions: Dict[str, dict] = {}  # token -> user_info
        self._load_users()
        os.makedirs(data_root, exist_ok=True)

    def _load_users(self):
        """从文件加载用户数据。"""
        if os.path.exists(self.users_file):
            with open(self.users_file, "r", encoding="utf-8") as f:
                self._users = json.load(f)
        else:
            # 创建默认管理员账户
            self._users = {}
            self._save_users()

    def _save_users(self):
        """持久化用户数据。"""
        with open(self.users_file, "w", encoding="utf-8") as f:
            json.dump(self._users, f, ensure_ascii=False, indent=2)

    def _hash_password(self, password: str, salt: str = None) -> Tuple[str, str]:
        """
        密码哈希（SHA256 + salt）。

        Returns:
            Tuple[hashed_password, salt]
        """
        if salt is None:
            salt = secrets.token_hex(16)
        hashed = hashlib.sha256(f"{salt}:{password}".encode()).hexdigest()
        return hashed, salt

    def register(
        self, username: str, password: str, role: str = "analyst"
    ) -> Tuple[bool, str]:
        """
        注册新用户。

        Args:
            username: 用户名（字母/数字/下划线，3-20字符）
            password: 密码（至少6位）
            role: 角色 (admin/analyst/viewer)

        Returns:
            Tuple[bool, str]: (是否成功, 信息)
        """
        # 校验用户名
        if not username or len(username) < 3 or len(username) > 20:
            return False, "用户名长度需在3-20字符之间"
        if not username.isalnum() and "_" not in username:
            return False, "用户名只能包含字母、数字、下划线"
        if username in self._users:
            return False, f"用户名 '{username}' 已存在"

        # 校验密码
        if len(password) < 6:
            return False, "密码长度至少6位"

        # 校验角色
        if role not in ("admin", "analyst", "viewer"):
            return False, f"无效角色: {role}"

        hashed, salt = self._hash_password(password)
        self._users[username] = {
            "username": username,
            "password_hash": hashed,
            "salt": salt,
            "role": role,
            "created_at": datetime.now().isoformat(),
            "last_login": "",
            "is_active": True,
        }
        self._save_users()

        # 创建用户数据目录
        user_dir = self.get_user_data_dir(username)
        os.makedirs(user_dir, exist_ok=True)
        os.makedirs(os.path.join(user_dir, "uploads"), exist_ok=True)
        os.makedirs(os.path.join(user_dir, "exports"), exist_ok=True)
        os.makedirs(os.path.join(user_dir, "history"), exist_ok=True)

        return True, f"用户 '{username}' 注册成功 (角色: {role})"

    def login(self, username: str, password: str) -> Tuple[bool, str, Optional[str]]:
        """
        用户登录，返回session token。

        Returns:
            Tuple[bool, str, Optional[token]]: (是否成功, 信息, session token)
        """
        if username not in self._users:
            return False, "用户名或密码错误", None

        user = self._users[username]
        if not user.get("is_active", True):
            return False, "账户已被禁用", None

        hashed, _ = self._hash_password(password, user["salt"])
        if hashed != user["password_hash"]:
            return False, "用户名或密码错误", None

        # 生成 session token
        token = secrets.token_urlsafe(32)
        self._sessions[token] = {
            "username": username,
            "role": user["role"],
            "login_time": datetime.now().isoformat(),
        }

        # 更新最后登录时间
        self._users[username]["last_login"] = datetime.now().isoformat()
        self._save_users()

        return True, f"登录成功，欢迎 {username}", token

    def validate_token(self, token: str) -> Optional[User]:
        """
        验证session token，返回用户信息。

        Args:
            token: session token

        Returns:
            Optional[User]: 用户信息，无效token返回None
        """
        session = self._sessions.get(token)
        if not session:
            return None

        username = session["username"]
        user_data = self._users.get(username)
        if not user_data or not user_data.get("is_active"):
            return None

        return User(
            username=username,
            role=user_data["role"],
            created_at=user_data["created_at"],
            last_login=user_data.get("last_login", ""),
        )

    def logout(self, token: str):
        """登出（销毁session）。"""
        self._sessions.pop(token, None)

    def has_permission(self, token: str, action: str) -> bool:
        """
        检查用户是否有执行某操作的权限。

        Args:
            token: session token
            action: 操作名 (upload, execute, export, manage_users)

        Returns:
            bool: 是否有权限
        """
        user = self.validate_token(token)
        if not user:
            return False

        # 权限矩阵
        permissions = {
            "admin": {"upload", "execute", "export", "manage_users", "view_all"},
            "analyst": {"upload", "execute", "export"},
            "viewer": {"export"},
        }
        allowed = permissions.get(user.role, set())
        return action in allowed

    def get_user_data_dir(self, username: str) -> str:
        """获取用户专属数据目录。"""
        return os.path.join(self.data_root, username)

    def list_users(self) -> List[Dict]:
        """列出所有用户（不含密码）。"""
        users = []
        for u in self._users.values():
            users.append({
                "username": u["username"],
                "role": u["role"],
                "created_at": u["created_at"],
                "last_login": u.get("last_login", ""),
                "is_active": u.get("is_active", True),
            })
        return users

    def update_user_role(self, admin_token: str, target_username: str, new_role: str) -> Tuple[bool, str]:
        """
        修改用户角色（仅admin可操作）。

        Args:
            admin_token: 管理员的session token
            target_username: 目标用户名
            new_role: 新角色

        Returns:
            Tuple[bool, str]
        """
        if not self.has_permission(admin_token, "manage_users"):
            return False, "权限不足，仅管理员可修改用户角色"

        if target_username not in self._users:
            return False, f"用户 '{target_username}' 不存在"

        if new_role not in ("admin", "analyst", "viewer"):
            return False, f"无效角色: {new_role}"

        self._users[target_username]["role"] = new_role
        self._save_users()
        return True, f"已将 '{target_username}' 角色修改为 {new_role}"

    def deactivate_user(self, admin_token: str, target_username: str) -> Tuple[bool, str]:
        """禁用用户（仅admin可操作）。"""
        if not self.has_permission(admin_token, "manage_users"):
            return False, "权限不足"

        if target_username not in self._users:
            return False, f"用户 '{target_username}' 不存在"

        # 不能禁用自己
        admin_user = self.validate_token(admin_token)
        if admin_user and admin_user.username == target_username:
            return False, "不能禁用自己的账户"

        self._users[target_username]["is_active"] = False
        self._save_users()
        return True, f"已禁用用户 '{target_username}'"

    def create_default_admin(self, password: str = "admin123") -> str:
        """
        创建默认管理员账户（首次启动时调用）。
        如果admin已存在则跳过。

        Returns:
            str: 创建信息
        """
        if "admin" in self._users:
            return "管理员账户已存在"
        ok, msg = self.register("admin", password, role="admin")
        return msg
