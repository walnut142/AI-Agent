# tests/test_security_sandbox.py - 权限沙箱单元测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import pandas as pd
from security_sandbox import SecuritySandbox, ASTSecurityAuditor, KeywordFilter


class TestASTAuditor:
    """AST 安全审计器测试。"""

    def test_safe_code_passes(self):
        auditor = ASTSecurityAuditor()
        code = "df = df.dropna()\nprint(df.head())"
        result = auditor.audit(code)
        assert result.is_safe
        assert len(result.violations) == 0

    def test_detects_exec(self):
        auditor = ASTSecurityAuditor()
        code = "exec('import os; os.system(\"rm -rf /\")')"
        result = auditor.audit(code)
        assert not result.is_safe
        assert any("exec" in v for v in result.violations)

    def test_detects_dunder_subclasses(self):
        auditor = ASTSecurityAuditor()
        code = "x = ''.__class__.__bases__[0].__subclasses__()"
        result = auditor.audit(code)
        assert not result.is_safe

    def test_detects_non_whitelist_import(self):
        auditor = ASTSecurityAuditor()
        code = "import socket\nsocket.connect(('127.0.0.1', 80))"
        result = auditor.audit(code)
        assert not result.is_safe
        assert any("socket" in v for v in result.violations)

    def test_allows_pandas_import(self):
        auditor = ASTSecurityAuditor()
        code = "import pandas as pd\ndf = pd.DataFrame({'a': [1,2,3]})"
        result = auditor.audit(code)
        assert result.is_safe

    def test_syntax_error_flagged(self):
        """语法错误标记为警告（非安全违规），允许执行时重试。"""
        auditor = ASTSecurityAuditor()
        code = "def foo(:\n  pass"
        result = auditor.audit(code)
        # 语法错误是警告，不是安全违规
        assert result.is_safe
        assert result.has_syntax_error
        assert len(result.warnings) >= 1


class TestKeywordFilter:
    """关键词过滤器测试。"""

    def test_clean_code(self):
        kf = KeywordFilter()
        code = "df = df[df['amount'] > 1000]\nprint(df.describe())"
        is_clean, violations = kf.check(code)
        assert is_clean
        assert len(violations) == 0

    def test_detects_os_system(self):
        kf = KeywordFilter()
        code = "os.system('ls')"
        is_clean, violations = kf.check(code)
        assert not is_clean

    def test_detects_subprocess(self):
        kf = KeywordFilter()
        code = "subprocess.call(['ls'])"
        is_clean, violations = kf.check(code)
        assert not is_clean


class TestSecuritySandbox:
    """安全沙箱集成测试。"""

    def test_safe_code_executes(self, sample_df):
        sandbox = SecuritySandbox()
        code = "df = df.dropna()"
        result = sandbox.safe_execute(code, df=sample_df)
        assert result["success"]
        assert result["result_df"] is not None
        assert len(result["result_df"]) < len(sample_df)  # 删除了空值行

    def test_dangerous_code_rejected(self, sample_df):
        sandbox = SecuritySandbox()
        code = "exec('import os')"
        result = sandbox.safe_execute(code, df=sample_df)
        assert not result["success"]
        assert result["security_audit"] is not None
        assert not result["security_audit"].is_safe

    def test_print_output_captured(self, sample_df):
        sandbox = SecuritySandbox()
        code = "print(df.shape)"
        result = sandbox.safe_execute(code, df=sample_df)
        assert result["success"]
        assert "102" in result["output"]  # sample_df 有 102 行（含重复注入）

    def test_df_copy_protection(self, sample_df):
        """沙箱内df修改不影响原始df。"""
        sandbox = SecuritySandbox()
        original_len = len(sample_df)
        sandbox.safe_execute("df = df.head(10)", df=sample_df)
        assert len(sample_df) == original_len  # 原始df未被修改

    def test_syntax_error_reported(self, sample_df):
        sandbox = SecuritySandbox()
        code = "df = df["
        result = sandbox.safe_execute(code, df=sample_df)
        assert not result["success"]
        assert "SyntaxError" in result["error"] or "语法错误" in result["error"]
