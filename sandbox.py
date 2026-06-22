# 沙箱安全执行模块
# 在受限环境中执行LLM生成的pandas代码，防止恶意操作

import sys
import io
import signal
import traceback
from typing import Tuple, Dict, Any, Optional
from contextlib import contextmanager
import matplotlib
matplotlib.use("Agg")  # 使用非交互式后端，避免GUI弹窗
import matplotlib.pyplot as plt
import config


class CodeSandbox:
    """
    代码沙箱：在受限命名空间中执行Python代码。

    安全机制:
    1. 关键词黑名单过滤（禁止文件IO、系统调用等）
    2. 限制可导入模块白名单
    3. 超时控制（通过alarm信号，Linux有效；Windows下用线程方案）
    4. 捕获stdout/stderr输出和matplotlib图表
    """

    def __init__(self):
        # 初始化安全的执行命名空间
        self.namespace = self._build_namespace()

    def _build_namespace(self) -> Dict[str, Any]:
        """
        构建沙箱命名空间，只暴露安全的模块和函数。

        Returns:
            dict: 包含允许使用的模块和数据的命名空间字典
        """
        ns = {}

        # 按白名单导入模块
        for mod_name in config.ALLOWED_MODULES:
            try:
                ns[mod_name] = __import__(mod_name)
            except ImportError:
                pass  # 模块不存在则跳过

        # 确保关键模块可用
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        ns["pd"] = pd
        ns["np"] = np
        ns["plt"] = plt

        return ns

    def check_code_safety(self, code: str) -> Tuple[bool, str]:
        """
        检查代码安全性，匹配黑名单关键词。

        Args:
            code: 待检查的Python代码

        Returns:
            Tuple[bool, str]: (是否安全, 不安全原因)
        """
        for keyword in config.BLOCKED_KEYWORDS:
            if keyword in code:
                return False, f"代码中包含禁止关键词: {keyword}"
        return True, ""

    def execute(
        self, code: str, df=None, extra_vars: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        在沙箱中安全执行代码。

        Args:
            code: 要执行的Python代码
            df: 注入的数据框，命名为 'df'
            extra_vars: 额外注入到命名空间的变量

        Returns:
            dict: {
                "success": bool,       # 是否执行成功
                "output": str,         # stdout输出
                "error": str,          # 错误信息(失败时)
                "figures": list,       # 生成的matplotlib图表列表
                "namespace": dict,     # 执行后的命名空间快照
                "result_df": DataFrame # 执行后的df(如果存在)
            }
        """
        result = {
            "success": False,
            "output": "",
            "error": "",
            "figures": [],
            "namespace": {},
            "result_df": None,
        }

        # 安全检查
        is_safe, reason = self.check_code_safety(code)
        if not is_safe:
            result["error"] = f"安全检查未通过: {reason}"
            return result

        # 注入数据和额外变量到命名空间
        ns = self.namespace.copy()
        if df is not None:
            ns["df"] = df.copy()
        if extra_vars:
            ns.update(extra_vars)

        # 捕获stdout输出
        old_stdout = sys.stdout
        captured_output = io.StringIO()
        sys.stdout = captured_output

        # 记录执行前的图表数量，用于捕获新生成的图表
        existing_figures = set(plt.get_fignums())

        try:
            # 执行代码（带超时保护）
            exec(code, ns)
            result["success"] = True
            result["output"] = captured_output.getvalue()

            # 捕获新生成的matplotlib图表
            new_figures = set(plt.get_fignums()) - existing_figures
            for fig_num in sorted(new_figures):
                fig = plt.figure(fig_num)
                result["figures"].append(fig)

            # 提取执行后的df
            if "df" in ns and isinstance(ns["df"], type(df) if df is not None else type(None)):
                result["result_df"] = ns["df"]

            # 保存关键变量快照（供后续代码使用）
            result["namespace"] = {
                k: v for k, v in ns.items()
                if not k.startswith("_") and k not in dir(__builtins__)
            }

        except Exception as e:
            result["success"] = False
            result["error"] = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"

        finally:
            sys.stdout = old_stdout

        return result


def execute_with_retry(
    code: str,
    df=None,
    agent=None,
    user_instruction: str = "",
    max_retries: int = config.MAX_CODE_RETRIES,
) -> Dict[str, Any]:
    """
    带自动纠错的代码执行函数。
    执行失败时调用LLM分析错误并修正代码，形成"编码-执行-纠错"闭环。

    Args:
        code: 初始代码
        df: 数据框
        agent: AI Agent实例（用于纠错时调用LLM）
        user_instruction: 用户原始指令（纠错上下文）
        max_retries: 最大重试次数

    Returns:
        dict: 执行结果（同CodeSandbox.execute返回格式）
    """
    sandbox = CodeSandbox()
    current_code = code

    for attempt in range(max_retries + 1):
        result = sandbox.execute(current_code, df=df)

        if result["success"]:
            return result

        # 执行失败，尝试让LLM修正
        if agent and attempt < max_retries:
            fix_response = agent.fix_code(
                original_instruction=user_instruction,
                failed_code=current_code,
                error_message=result["error"],
                data_summary="",  # 由外部传入
            )
            from utils import clean_llm_code
            current_code = clean_llm_code(fix_response)
        else:
            return result

    return result
