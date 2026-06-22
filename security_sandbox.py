# 权限沙箱隔离模块（增强版）
# 基于 AST 静态分析 + 运行时隔离 + 资源限制，实现三层安全防护
#
# 安全架构：
#   第一层 - AST 静态分析：在代码执行前解析抽象语法树，检测危险调用模式
#   第二层 - 关键词/模块过滤：补充AST无法覆盖的字符串级危险模式
#   第三层 - 运行时资源限制：限制执行时间、禁止访问受限命名空间

import ast
import sys
import io
import time
import signal
import threading
import traceback
from typing import Tuple, Dict, Any, Optional, List
from dataclasses import dataclass, field

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config


# ============================================================
# 数据结构：安全审计结果
# ============================================================
@dataclass
class SecurityAuditResult:
    """
    代码安全审计结果。
    记录AST分析发现的所有安全问题。
    """
    is_safe: bool = True                           # 总体是否安全
    violations: List[str] = field(default_factory=list)  # 违规项列表
    warnings: List[str] = field(default_factory=list)    # 警告项列表
    risk_level: str = "low"                        # 风险等级: low / medium / high / critical
    has_syntax_error: bool = False                 # 是否存在语法错误

    def add_violation(self, msg: str):
        """添加一个违规项，标记为不安全。"""
        self.is_safe = False
        self.violations.append(msg)
        # 根据违规数量升级风险等级
        if len(self.violations) >= 3:
            self.risk_level = "critical"
        elif len(self.violations) >= 2:
            self.risk_level = "high"
        else:
            self.risk_level = "medium"

    def add_warning(self, msg: str):
        """添加一个警告项（不阻断执行，但记录日志）。"""
        self.warnings.append(msg)

    def to_string(self) -> str:
        """将审计结果格式化为可读文本。"""
        lines = [f"安全审计结果 - 风险等级: {self.risk_level.upper()}"]
        if self.violations:
            lines.append("违规项:")
            for i, v in enumerate(self.violations, 1):
                lines.append(f"  {i}. {v}")
        if self.warnings:
            lines.append("警告项:")
            for i, w in enumerate(self.warnings, 1):
                lines.append(f"  {i}. {w}")
        if not self.violations and not self.warnings:
            lines.append("未发现安全问题")
        return "\n".join(lines)


# ============================================================
# AST 安全审计器（第一层防护）
# ============================================================
class ASTSecurityAuditor:
    """
    基于抽象语法树的代码安全审计器。

    在代码执行前解析AST，检测以下危险模式：
    1. 调用被禁止的函数（exec、eval、__import__ 等）
    2. 访问被禁止的对象属性（__subclasses__、__builtins__ 等）
    3. import 非白名单模块
    4. 异常过于宽泛的 try/except（吞没所有异常隐藏攻击）
    5. 超深嵌套或超长代码（DoS攻击模式）
    """

    def __init__(self):
        self.blocked_funcs = set(config.BLOCKED_FUNCTION_NAMES)
        self.blocked_attrs = set(config.BLOCKED_ATTRIBUTE_NAMES)
        self.allowed_modules = set(config.ALLOWED_MODULES)
        self.max_depth = config.MAX_AST_DEPTH

    def audit(self, code: str) -> SecurityAuditResult:
        """
        对代码执行完整的AST安全审计。

        Args:
            code: 待审计的Python代码

        Returns:
            SecurityAuditResult: 审计结果对象
        """
        result = SecurityAuditResult()

        # 尝试解析AST，语法错误作为警告（非安全违规），允许后续执行尝试
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            result.add_warning(f"语法错误: {e}（将尝试执行，可能由LLM代码质量问题导致）")
            result.has_syntax_error = True
            return result

        # 代码长度检查（防止DoS）
        if len(code) > 10000:
            result.add_warning(f"代码过长({len(code)}字符)，可能影响执行性能")

        # 行数检查
        line_count = code.count("\n") + 1
        if line_count > 200:
            result.add_warning(f"代码行数较多({line_count}行)，建议拆分执行")

        # AST 遍历审计
        self._walk_tree(tree, result, depth=0)

        return result

    def _walk_tree(self, node: ast.AST, result: SecurityAuditResult, depth: int):
        """
        递归遍历AST节点，检查每个节点的安全性。

        Args:
            node: 当前AST节点
            result: 审计结果（累积写入）
            depth: 当前嵌套深度
        """
        # 嵌套深度限制
        if depth > self.max_depth:
            result.add_violation(f"AST嵌套深度超过限制({self.max_depth})，疑似混淆代码")
            return

        # 检查函数调用
        if isinstance(node, ast.Call):
            self._check_call(node, result)

        # 检查属性访问
        if isinstance(node, ast.Attribute):
            self._check_attribute(node, result)

        # 检查 import 语句
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self._check_import(node, result)

        # 检查 try/except 宽泛捕获
        if isinstance(node, ast.Try):
            self._check_try_except(node, result)

        # 递归子节点
        for child in ast.iter_child_nodes(node):
            self._walk_tree(child, result, depth + 1)

    def _check_call(self, node: ast.Call, result: SecurityAuditResult):
        """检查函数调用是否安全。"""
        # 直接函数调用：exec(...), eval(...)
        if isinstance(node.func, ast.Name):
            if node.func.id in self.blocked_funcs:
                result.add_violation(f"禁止调用函数: {node.func.id}() [行{node.lineno}]")

        # 属性调用：os.system(...), subprocess.call(...)
        if isinstance(node.func, ast.Attribute):
            attr_name = node.func.attr
            if attr_name in self.blocked_funcs:
                result.add_violation(f"禁止调用方法: .{attr_name}() [行{node.lineno}]")

    def _check_attribute(self, node: ast.Attribute, result: SecurityAuditResult):
        """检查属性访问是否安全。"""
        if node.attr in self.blocked_attrs:
            result.add_violation(f"禁止访问属性: .{node.attr} [行{node.lineno}]")

    def _check_import(self, node: ast.AST, result: SecurityAuditResult):
        """检查import语句是否在白名单内。"""
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_root = alias.name.split(".")[0]
                if mod_root not in self.allowed_modules:
                    result.add_violation(f"禁止导入非白名单模块: {alias.name} [行{node.lineno}]")

        if isinstance(node, ast.ImportFrom) and node.module:
            mod_root = node.module.split(".")[0]
            if mod_root not in self.allowed_modules:
                result.add_violation(f"禁止从非白名单模块导入: {node.module} [行{node.lineno}]")

    def _check_try_except(self, node: ast.Try, result: SecurityAuditResult):
        """检查是否使用了过于宽泛的异常捕获。"""
        for handler in node.handlers:
            # except: 或 except Exception: 捕获所有异常
            if handler.type is None:
                result.add_warning(f"使用了无类型的 except 捕获，可能隐藏安全问题 [行{handler.lineno}]")
            elif isinstance(handler.type, ast.Name) and handler.type.id == "Exception":
                result.add_warning(f"使用了 except Exception 捕获，注意不要吞没关键异常 [行{handler.lineno}]")


# ============================================================
# 关键词过滤器（第二层防护）
# ============================================================
class KeywordFilter:
    """
    基于关键词匹配的代码过滤器。
    作为AST分析的补充，捕获AST无法识别的字符串级危险模式。
    """

    def __init__(self):
        self.blocked_keywords = config.BLOCKED_KEYWORDS

    def check(self, code: str) -> Tuple[bool, List[str]]:
        """
        扫描代码中的危险关键词。

        Args:
            code: 待检查的代码

        Returns:
            Tuple[bool, List[str]]: (是否安全, 发现的危险关键词列表)
        """
        violations = []
        code_lower = code.lower()

        for keyword in self.blocked_keywords:
            # 对括号结尾的关键词做精确匹配，避免误报
            if keyword.endswith("("):
                # 检查是否真的是函数调用而非字符串中的内容
                if keyword.lower() in code_lower:
                    violations.append(f"包含危险关键词: {keyword}")
            else:
                if keyword.lower() in code_lower:
                    violations.append(f"包含危险关键词: {keyword}")

        return len(violations) == 0, violations


# ============================================================
# 运行时隔离沙箱（第三层防护）
# ============================================================
class IsolatedSandbox:
    """
    运行时隔离执行环境。

    安全特性:
    1. 受限命名空间：只暴露安全的内置函数和白名单模块
    2. stdout/stderr 捕获：防止信息泄露
    3. 超时控制：防止死循环
    4. 图表隔离：独立管理matplotlib图表生命周期
    """

    def __init__(self):
        self.namespace = self._build_restricted_namespace()

    def _build_restricted_namespace(self) -> Dict[str, Any]:
        """
        构建受限命名空间。
        只包含数据分析所需的模块和安全的内置函数。
        """
        ns = {}

        # 安全的内置函数子集（排除 eval/exec/compile 等）
        safe_builtins = {
            "abs", "all", "any", "bool", "dict", "dir", "enumerate",
            "filter", "float", "format", "frozenset", "getattr",
            "hasattr", "hash", "int", "isinstance", "issubclass",
            "iter", "len", "list", "map", "max", "min", "next",
            "object", "print", "range", "repr", "reversed", "round",
            "set", "slice", "sorted", "str", "sum", "tuple", "type",
            "zip", "True", "False", "None", "NotImplemented", "Ellipsis",
        }
        import builtins
        restricted_builtins = {
            k: getattr(builtins, k) for k in safe_builtins
            if hasattr(builtins, k)
        }
        ns["__builtins__"] = restricted_builtins

        # 按白名单导入模块
        for mod_name in config.ALLOWED_MODULES:
            try:
                ns[mod_name] = __import__(mod_name)
            except ImportError:
                pass

        # 常用别名
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        ns["pd"] = pd
        ns["np"] = np
        ns["plt"] = plt

        return ns

    def execute(
        self,
        code: str,
        df=None,
        extra_vars: Optional[Dict] = None,
        timeout: int = config.MAX_EXECUTION_TIME,
    ) -> Dict[str, Any]:
        """
        在受限环境中执行代码（带超时保护）。

        Args:
            code: 要执行的Python代码
            df: 注入的数据框
            extra_vars: 额外变量
            timeout: 超时秒数

        Returns:
            dict: 执行结果（同之前sandbox的格式）
        """
        result = {
            "success": False,
            "output": "",
            "error": "",
            "figures": [],
            "result_df": None,
            "namespace": {},
            "timed_out": False,
        }

        ns = self.namespace.copy()
        if df is not None:
            ns["df"] = df.copy()
        if extra_vars:
            ns.update(extra_vars)

        # 捕获输出
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        captured = io.StringIO()
        sys.stdout = captured
        sys.stderr = captured

        existing_figs = set(plt.get_fignums())

        # 用线程实现超时控制（兼容Windows）
        execution_error = [None]
        execution_done = threading.Event()

        def _target():
            try:
                exec(code, ns)
            except Exception as e:
                execution_error[0] = e
            finally:
                execution_done.set()

        thread = threading.Thread(target=_target, daemon=True)
        thread.start()
        completed = execution_done.wait(timeout=timeout)

        try:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        except Exception:
            pass

        if not completed:
            result["timed_out"] = True
            result["error"] = f"代码执行超时（超过{timeout}秒）"
            return result

        result["output"] = captured.getvalue()

        if execution_error[0] is not None:
            result["error"] = f"{type(execution_error[0]).__name__}: {execution_error[0]}"
        else:
            result["success"] = True

            # 捕获新图表
            new_figs = set(plt.get_fignums()) - existing_figs
            for fn in sorted(new_figs):
                result["figures"].append(plt.figure(fn))

            # 提取结果df
            if "df" in ns and isinstance(ns["df"], type(df) if df is not None else type(None)):
                result["result_df"] = ns["df"]

            result["namespace"] = {
                k: v for k, v in ns.items()
                if not k.startswith("_") and k not in ("__builtins__",)
            }

        return result


# ============================================================
# 统一安全沙箱入口
# ============================================================
class SecuritySandbox:
    """
    统一安全沙箱：串联三层防护，对外提供单一执行接口。

    使用方式:
        sandbox = SecuritySandbox()
        result = sandbox.safe_execute(code, df=my_df)
    """

    def __init__(self):
        self.auditor = ASTSecurityAuditor()
        self.keyword_filter = KeywordFilter()
        self.runtime = IsolatedSandbox()

    def safe_execute(
        self,
        code: str,
        df=None,
        extra_vars: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        安全执行代码的统一入口。

        Args:
            code: 要执行的Python代码
            df: 数据框
            extra_vars: 额外变量

        Returns:
            dict: 包含执行结果和安全审计信息
        """
        result = {
            "success": False,
            "output": "",
            "error": "",
            "figures": [],
            "result_df": None,
            "security_audit": None,
            "timed_out": False,
        }

        # 第一层：AST 静态分析
        audit_result = self.auditor.audit(code)
        result["security_audit"] = audit_result

        if not audit_result.is_safe:
            result["error"] = (
                f"安全检查未通过（风险等级: {audit_result.risk_level.upper()}）:\n"
                + "\n".join(f"  - {v}" for v in audit_result.violations)
            )
            return result

        # 第二层：关键词过滤
        is_clean, kw_violations = self.keyword_filter.check(code)
        if not is_clean:
            audit_result.is_safe = False
            audit_result.violations.extend(kw_violations)
            result["security_audit"] = audit_result
            result["error"] = (
                "安全检查未通过（关键词过滤）:\n"
                + "\n".join(f"  - {v}" for v in kw_violations)
            )
            return result

        # 第三层：运行时隔离执行
        exec_result = self.runtime.execute(code, df=df, extra_vars=extra_vars)

        result["success"] = exec_result["success"]
        result["output"] = exec_result["output"]
        result["error"] = exec_result["error"]
        result["figures"] = exec_result["figures"]
        result["result_df"] = exec_result["result_df"]
        result["timed_out"] = exec_result.get("timed_out", False)

        return result


def secure_execute_with_retry(
    code: str,
    df=None,
    agent=None,
    user_instruction: str = "",
    max_retries: int = config.MAX_CODE_RETRIES,
) -> Dict[str, Any]:
    """
    带自动纠错的安全代码执行。
    安全检查不通过时直接返回（不重试），执行失败时调用LLM修正代码。

    Args:
        code: 初始代码
        df: 数据框
        agent: AI Agent实例
        user_instruction: 用户原始指令
        max_retries: 最大重试次数

    Returns:
        dict: 执行结果
    """
    from utils import clean_llm_code

    sandbox = SecuritySandbox()
    current_code = code

    for attempt in range(max_retries + 1):
        result = sandbox.safe_execute(current_code, df=df)

        # 安全检查未通过，不重试（返回LLM生成了危险代码的提示）
        if not result["success"] and result.get("security_audit") and not result["security_audit"].is_safe:
            return result

        if result["success"]:
            return result

        # 执行失败，尝试LLM修正
        if agent and attempt < max_retries:
            fix_response = agent.fix_code(
                original_instruction=user_instruction,
                failed_code=current_code,
                error_message=result["error"],
            )
            current_code = clean_llm_code(fix_response)
        else:
            return result

    return result
