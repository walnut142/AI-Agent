# Agent 工具调用链模块
# 实现 ReAct 风格的工具选择与执行，Agent 自动规划任务分解
#
# 架构：
#   ToolRegistry（工具注册表）
#     ├── anomaly_tool      — 异常检测
#     ├── db_query_tool     — 数据库查询
#     ├── join_tool         — 多表关联
#     ├── chart_tool        — 图表生成
#     └── code_exec_tool    — pandas代码执行
#   Agent 通过 function_calling 选择工具，观察结果后决定下一步

import json
from typing import List, Dict, Any, Callable, Optional
from dataclasses import dataclass, field


# ============================================================
# 工具定义（供 LLM function calling 使用）
# ============================================================

# OpenAI / DeepSeek function calling 格式的工具定义
AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_pandas_code",
            "description": "执行 pandas/matplotlib/plotly 代码来处理数据、生成图表。数据已加载在变量 df 中。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "要执行的Python代码，使用df访问数据框，用print()输出结果，用plotly生成交互图表",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "简述为什么选择这段代码（1句话）",
                    },
                },
                "required": ["code", "reasoning"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_anomaly_detection",
            "description": "对当前数据执行异常检测，识别离群点、缺失值、重复行、格式异常、低频类别等数据质量问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "为什么需要执行异常检测",
                    },
                },
                "required": ["reasoning"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "连接数据库并执行SQL查询，返回DataFrame。用于从MySQL/PostgreSQL加载数据。",
            "parameters": {
                "type": "object",
                "properties": {
                    "db_type": {
                        "type": "string",
                        "enum": ["mysql", "postgresql"],
                        "description": "数据库类型",
                    },
                    "connection_params": {
                        "type": "object",
                        "description": "连接参数: host, port, user, password, database",
                    },
                    "sql": {
                        "type": "string",
                        "description": "要执行的SQL查询语句",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "为什么需要查询这个数据库",
                    },
                },
                "required": ["db_type", "sql", "reasoning"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "join_tables",
            "description": "将两个DataFrame按指定键进行JOIN关联（inner/left/right/outer）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "left_table": {
                        "type": "string",
                        "description": "左表变量名（如 df, orders_df）",
                    },
                    "right_table": {
                        "type": "string",
                        "description": "右表变量名",
                    },
                    "on": {
                        "type": "string",
                        "description": "关联键列名",
                    },
                    "how": {
                        "type": "string",
                        "enum": ["inner", "left", "right", "outer"],
                        "description": "JOIN类型",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "为什么需要关联这两张表",
                    },
                },
                "required": ["left_table", "right_table", "on", "how", "reasoning"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_chart",
            "description": "使用Plotly生成交互式图表（柱状图/折线图/散点图/热力图/饼图/箱线图/直方图）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "chart_type": {
                        "type": "string",
                        "enum": ["bar", "line", "scatter", "heatmap", "pie", "box", "histogram"],
                        "description": "图表类型",
                    },
                    "params": {
                        "type": "object",
                        "description": "图表参数（列名、标题、颜色等），格式取决于chart_type",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "为什么选择这种图表类型",
                    },
                },
                "required": ["chart_type", "params", "reasoning"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_complete",
            "description": "当任务已完成时调用，总结所有执行结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "任务完成总结（包含关键发现和建议）",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]


# ============================================================
# 工具执行器
# ============================================================
@dataclass
class ToolCallResult:
    """单个工具调用的结果。"""
    tool_name: str
    arguments: dict
    success: bool
    output: str
    figures: list = field(default_factory=list)
    result_df: Any = None  # DataFrame or None


class ToolExecutor:
    """
    工具执行器：根据工具名调度到对应的处理函数。
    """

    def __init__(self, processor=None, db_connector=None):
        """
        Args:
            processor: DataProcessor实例（用于执行代码、异常检测）
            db_connector: 数据库连接器实例（用于数据库查询）
        """
        self.processor = processor
        self.db_connector = db_connector

    def execute(self, tool_name: str, arguments: dict) -> ToolCallResult:
        """
        根据工具名执行对应逻辑。

        Args:
            tool_name: 工具名
            arguments: 工具参数

        Returns:
            ToolCallResult: 执行结果
        """
        dispatch = {
            "execute_pandas_code": self._exec_pandas_code,
            "run_anomaly_detection": self._run_anomaly,
            "query_database": self._query_db,
            "join_tables": self._join_tables,
            "generate_chart": self._generate_chart,
            "task_complete": self._task_complete,
        }

        handler = dispatch.get(tool_name)
        if handler is None:
            return ToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                success=False,
                output=f"未知工具: {tool_name}",
            )

        try:
            return handler(arguments)
        except Exception as e:
            return ToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                success=False,
                output=f"工具执行出错: {type(e).__name__}: {e}",
            )

    def _exec_pandas_code(self, args: dict) -> ToolCallResult:
        """执行 pandas 代码。"""
        from security_sandbox import SecuritySandbox
        from utils import clean_llm_code

        code = clean_llm_code(args.get("code", ""))
        sandbox = SecuritySandbox()
        df = self.processor.get_current_df() if self.processor else None
        result = sandbox.safe_execute(code, df=df)

        # 更新 processor 中的 df
        if result["success"] and result.get("result_df") is not None and self.processor:
            self.processor.df = result["result_df"]

        return ToolCallResult(
            tool_name="execute_pandas_code",
            arguments=args,
            success=result["success"],
            output=result.get("output", "") or result.get("error", ""),
            figures=result.get("figures", []),
            result_df=result.get("result_df"),
        )

    def _run_anomaly(self, args: dict) -> ToolCallResult:
        """执行异常检测。"""
        if not self.processor:
            return ToolCallResult(
                tool_name="run_anomaly_detection",
                arguments=args,
                success=False,
                output="处理器未初始化",
            )

        result = self.processor.run_anomaly_check()
        return ToolCallResult(
            tool_name="run_anomaly_detection",
            arguments=args,
            success=result["success"],
            output=result.get("raw_markdown", result.get("error", "")),
            result_df=result.get("anomaly_df"),
        )

    def _query_db(self, args: dict) -> ToolCallResult:
        """执行数据库查询。"""
        from db_connector import create_connector

        db_type = args.get("db_type", "mysql")
        conn_params = args.get("connection_params", {})
        sql = args.get("sql", "")

        try:
            connector = create_connector(db_type, **conn_params)
            connector.connect()
            df = connector.query(sql)
            connector.disconnect()

            # 将查询结果加载到 processor
            if self.processor and df is not None:
                self.processor.df = df

            return ToolCallResult(
                tool_name="query_database",
                arguments=args,
                success=True,
                output=f"查询成功: {len(df)}行 × {len(df.columns)}列",
                result_df=df,
            )
        except Exception as e:
            return ToolCallResult(
                tool_name="query_database",
                arguments=args,
                success=False,
                output=f"数据库查询失败: {e}",
            )

    def _join_tables(self, args: dict) -> ToolCallResult:
        """执行多表JOIN。"""
        from plotly_charts import multi_table_join

        left_name = args.get("left_table", "df")
        right_name = args.get("right_table", "")
        on = args.get("on", "")
        how = args.get("how", "inner")

        if not self.processor:
            return ToolCallResult(
                tool_name="join_tables", arguments=args,
                success=False, output="处理器未初始化",
            )

        # 从命名空间获取表
        left_df = self.processor.get_current_df()
        # right_df 需要通过 processor 的额外变量获取
        right_df = getattr(self.processor, "_extra_dfs", {}).get(right_name)

        if left_df is None or right_df is None:
            return ToolCallResult(
                tool_name="join_tables", arguments=args,
                success=False,
                output=f"表未找到: left={left_name}(exists={left_df is not None}), "
                       f"right={right_name}(exists={right_df is not None})",
            )

        merged = multi_table_join(left_df, right_df, on=on, how=how)
        self.processor.df = merged

        return ToolCallResult(
            tool_name="join_tables", arguments=args,
            success=True,
            output=f"JOIN完成: {len(merged)}行 × {len(merged.columns)}列 (how={how}, on={on})",
            result_df=merged,
        )

    def _generate_chart(self, args: dict) -> ToolCallResult:
        """生成Plotly图表。"""
        import plotly_charts

        chart_type = args.get("chart_type", "bar")
        params = args.get("params", {})

        df = self.processor.get_current_df() if self.processor else None
        if df is None:
            return ToolCallResult(
                tool_name="generate_chart", arguments=args,
                success=False, output="数据未加载",
            )

        chart_funcs = {
            "bar": plotly_charts.bar_chart,
            "line": plotly_charts.line_chart,
            "scatter": plotly_charts.scatter_chart,
            "heatmap": plotly_charts.heatmap,
            "pie": plotly_charts.pie_chart,
            "box": plotly_charts.box_chart,
            "histogram": plotly_charts.histogram,
        }

        func = chart_funcs.get(chart_type)
        if not func:
            return ToolCallResult(
                tool_name="generate_chart", arguments=args,
                success=False, output=f"不支持的图表类型: {chart_type}",
            )

        try:
            # heatmap 接收 corr() 结果
            if chart_type == "heatmap":
                corr_df = df.select_dtypes(include="number").corr()
                fig = func(corr_df, **{k: v for k, v in params.items() if k != "df"})
            else:
                fig = func(df, **params)

            return ToolCallResult(
                tool_name="generate_chart", arguments=args,
                success=True,
                output=f"已生成 {chart_type} 图表",
                figures=[fig],
            )
        except Exception as e:
            return ToolCallResult(
                tool_name="generate_chart", arguments=args,
                success=False, output=f"图表生成失败: {e}",
            )

    def _task_complete(self, args: dict) -> ToolCallResult:
        """任务完成标记。"""
        return ToolCallResult(
            tool_name="task_complete",
            arguments=args,
            success=True,
            output=args.get("summary", "任务已完成"),
        )
