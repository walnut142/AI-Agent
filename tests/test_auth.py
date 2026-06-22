# tests/test_auth.py - 权限管理模块单元测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from auth import AuthManager, User


class TestAuthManager:
    """用户认证与权限管理测试。"""

    def test_register_and_login(self, tmp_path):
        auth = AuthManager(
            users_file=str(tmp_path / "users.json"),
            data_root=str(tmp_path / "data"),
        )
        ok, msg = auth.register("testuser", "password123", "analyst")
        assert ok
        assert "成功" in msg

        ok, msg, token = auth.login("testuser", "password123")
        assert ok
        assert token is not None

        user = auth.validate_token(token)
        assert user is not None
        assert user.username == "testuser"
        assert user.role == "analyst"

    def test_duplicate_register_fails(self, tmp_path):
        auth = AuthManager(users_file=str(tmp_path / "users.json"), data_root=str(tmp_path / "data"))
        auth.register("user1", "pass123", "analyst")
        ok, msg = auth.register("user1", "pass456", "analyst")
        assert not ok
        assert "已存在" in msg

    def test_wrong_password_fails(self, tmp_path):
        auth = AuthManager(users_file=str(tmp_path / "users.json"), data_root=str(tmp_path / "data"))
        auth.register("user2", "correct_pass", "analyst")
        ok, msg, token = auth.login("user2", "wrong_pass")
        assert not ok
        assert token is None

    def test_permission_matrix(self, tmp_path):
        auth = AuthManager(users_file=str(tmp_path / "users.json"), data_root=str(tmp_path / "data"))
        auth.register("admin1", "pass123", "admin")
        auth.register("analyst1", "pass123", "analyst")
        auth.register("viewer1", "pass123", "viewer")

        _, _, admin_token = auth.login("admin1", "pass123")
        _, _, analyst_token = auth.login("analyst1", "pass123")
        _, _, viewer_token = auth.login("viewer1", "pass123")

        # admin 有所有权限
        assert auth.has_permission(admin_token, "upload")
        assert auth.has_permission(admin_token, "execute")
        assert auth.has_permission(admin_token, "manage_users")

        # analyst 可上传和执行
        assert auth.has_permission(analyst_token, "upload")
        assert auth.has_permission(analyst_token, "execute")
        assert not auth.has_permission(analyst_token, "manage_users")

        # viewer 只能导出
        assert not auth.has_permission(viewer_token, "upload")
        assert not auth.has_permission(viewer_token, "execute")
        assert auth.has_permission(viewer_token, "export")

    def test_invalid_token_returns_none(self, tmp_path):
        auth = AuthManager(users_file=str(tmp_path / "users.json"), data_root=str(tmp_path / "data"))
        assert auth.validate_token("invalid_token") is None

    def test_user_data_dir_isolation(self, tmp_path):
        auth = AuthManager(users_file=str(tmp_path / "users.json"), data_root=str(tmp_path / "data"))
        auth.register("alice", "pass123", "analyst")
        auth.register("bob", "pass123", "analyst")

        alice_dir = auth.get_user_data_dir("alice")
        bob_dir = auth.get_user_data_dir("bob")
        assert alice_dir != bob_dir
        assert "alice" in alice_dir
        assert "bob" in bob_dir

    def test_update_role(self, tmp_path):
        auth = AuthManager(users_file=str(tmp_path / "users.json"), data_root=str(tmp_path / "data"))
        auth.register("admin1", "pass123", "admin")
        auth.register("user3", "pass123", "viewer")
        _, _, admin_token = auth.login("admin1", "pass123")

        ok, msg = auth.update_user_role(admin_token, "user3", "analyst")
        assert ok

        _, _, user_token = auth.login("user3", "pass123")
        assert auth.has_permission(user_token, "execute")  # 现在是analyst了

    def test_deactivate_user(self, tmp_path):
        auth = AuthManager(users_file=str(tmp_path / "users.json"), data_root=str(tmp_path / "data"))
        auth.register("admin1", "pass123", "admin")
        auth.register("user4", "pass123", "analyst")
        _, _, admin_token = auth.login("admin1", "pass123")

        auth.deactivate_user(admin_token, "user4")
        ok, msg, token = auth.login("user4", "pass123")
        assert not ok
        assert "禁用" in msg

    def test_create_default_admin(self, tmp_path):
        auth = AuthManager(users_file=str(tmp_path / "users.json"), data_root=str(tmp_path / "data"))
        msg = auth.create_default_admin("admin_pass")
        assert "成功" in msg or "已存在" in msg

        # 重复创建
        msg2 = auth.create_default_admin("admin_pass")
        assert "已存在" in msg2
