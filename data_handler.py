# 数据处理编排模块（增强版）
# 集成权限安全沙箱 + 异常检测 + RAG 知识库
# 串联 安全审计 → RAG增强 → 代码生成 → 沙箱执行 → 纠错 → 报告 的完整流程

import time
from typing import Dict, List, Optional
import pandas as pd
import matplotlib.pyplot as plt

from agent import DataAgent
from security_sandbox import SecuritySandbox, secure_execute_with_retry
from anomaly_detector import run_anomaly_detection, AnomalyDetectionResult
from utils import get_data_summary, clean_llm_code, extract_code_blocks


class DataProcessor:
    """
    数据处理编排器（集成安全沙箱+异常检测）。

    工作流程（思考-编码-执行-纠错闭环）:
    1. [思考] 分析用户指令 + 数据结构，RAG检索参考代码
    2. [安全审计] AST静态分析 + 关键词过滤，拒绝危险代码
    3. [编码] LLM生成pandas/matplotlib代码（RAG增强）
    4. [执行] 权限沙箱隔离执行（受限命名空间 + 超时保护）
    5. [纠错] 执行失败时LLM分析错误并修正代码，重试执行
    6. [报告] 生成文字版数据分析总结
    """

    def __init__(self, agent: DataAgent):
        """
        Args:
            agent: AI Agent实例（应已注入RAG知识库）
        """
        self.agent = agent
        self.sandbox = SecuritySandbox()
        self.df: Optional[pd.DataFrame] = None
        self.data_summary: str = ""
        self.processing_history: List[Dict] = []
        self.last_anomaly_result: Optional[AnomalyDetectionResult] = None
        self._extra_dfs: Dict[str, pd.DataFrame] = {}  # 多表JOIN时存储额外DataFrame

    def load_data(self, df: pd.DataFrame) -> Dict:
        """加载数据框并生成摘要。"""
        self.df = df
        self.data_summary = get_data_summary(df)
        return {
            "success": True,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "summary": self.data_summary,
        }

    def process_instruction(self, user_instruction: str) -> Dict:
        """
        处理用户指令，执行完整的增强版闭环流程。

        Args:
            user_instruction: 用户自然语言指令

        Returns:
            dict: 完整处理结果
        """
        start_time = time.time()
        result = {
            "success": False,
            "instruction": user_instruction,
            "code": "",
            "output": "",
            "figures": [],
            "result_df": None,
            "report": "",
            "retry_count": 0,
            "elapsed_time": 0,
            "security_audit": None,
        }

        if self.df is None:
            result["output"] = "错误：请先上传数据文件。"
            return result

        # Step 1: LLM 生成代码（已通过 RAG 知识库增强）
        llm_response = self.agent.generate_code(
            user_instruction, self.data_summary
        )
        code = clean_llm_code(llm_response)
        code_blocks = extract_code_blocks(llm_response)
        if len(code_blocks) > 1:
            code = "\n\n".join(code_blocks)
        result["code"] = code

        # Step 2: 安全沙箱执行（含自动纠错）
        exec_result = secure_execute_with_retry(
            code=code,
            df=self.df,
            agent=self.agent,
            user_instruction=user_instruction,
        )

        result["success"] = exec_result["success"]
        result["output"] = exec_result.get("output", "")
        result["figures"] = exec_result.get("figures", [])
        result["result_df"] = exec_result.get("result_df")
        result["security_audit"] = exec_result.get("security_audit")

        if not exec_result["success"]:
            # 区分安全拒绝和执行错误
            if result["security_audit"] and not result["security_audit"].is_safe:
                result["output"] = (
                    f"安全拒绝: LLM生成的代码未通过安全审计。\n"
                    f"{result['security_audit'].to_string()}"
                )
            else:
                result["output"] = f"执行失败: {exec_result.get('error', '未知错误')}"

        # 更新内部数据状态
        if exec_result.get("result_df") is not None:
            self.df = exec_result["result_df"]
            self.data_summary = get_data_summary(self.df)

        # Step 3: 生成分析报告
        if result["success"]:
            result["report"] = self.agent.generate_report(
                user_instruction=user_instruction,
                code=code,
                output=result["output"],
                has_figures=len(result["figures"]) > 0,
            )

        result["elapsed_time"] = round(time.time() - start_time, 2)
        self.processing_history.append({
            "instruction": user_instruction,
            "success": result["success"],
            "elapsed_time": result["elapsed_time"],
        })

        return result

    def run_anomaly_check(self) -> Dict:
        """
        执行数据异常检测，并让LLM生成解读报告。

        Returns:
            dict: {
                "success": bool,
                "anomaly_result": AnomalyDetectionResult,
                "anomaly_df": DataFrame,
                "report": str,
            }
        """
        if self.df is None:
            return {"success": False, "error": "请先上传数据文件。"}

        # 执行异常检测
        anomaly_result = run_anomaly_detection(self.df)
        self.last_anomaly_result = anomaly_result

        # LLM 生成异常解读报告
        llm_report = self.agent.generate_anomaly_report(
            anomaly_summary=anomaly_result.to_markdown(),
            data_summary=self.data_summary,
        )

        return {
            "success": True,
            "anomaly_result": anomaly_result,
            "anomaly_df": anomaly_result.to_dataframe(),
            "report": llm_report,
            "raw_markdown": anomaly_result.to_markdown(),
        }

    def get_current_df(self) -> Optional[pd.DataFrame]:
        """获取当前数据框。"""
        return self.df

    def get_all_figures(self) -> list:
        """获取当前会话中所有未关闭的图表。"""
        return [plt.figure(i) for i in plt.get_fignums()]

    def add_table(self, name: str, df: pd.DataFrame):
        """注册额外的数据表（供多表JOIN使用）。"""
        self._extra_dfs[name] = df

    def reset(self):
        """重置处理器状态。"""
        self.df = None
        self.data_summary = ""
        self.processing_history = []
        self.last_anomaly_result = None
        self._extra_dfs = {}
        plt.close("all")
