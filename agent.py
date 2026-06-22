# AI Agent 核心逻辑模块（增强版）
# 集成 RAG 知识库 + ReAct 工具调用链
# Agent 可自动规划任务，选择工具（异常检测/数据库查询/多表JOIN/图表生成/代码执行）

import json
import time
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from openai import OpenAI
import config


@dataclass
class AgentStep:
    """Agent 工具调用链中的单步记录。"""
    step_num: int
    tool_name: str
    reasoning: str
    arguments: dict
    output: str
    success: bool
    figures: list = field(default_factory=list)
    result_df: Any = None
    elapsed: float = 0.0


@dataclass
class AgentPlanResult:
    """Agent 工具调用链的完整执行结果。"""
    steps: List[AgentStep] = field(default_factory=list)
    final_summary: str = ""
    total_elapsed: float = 0.0
    all_figures: list = field(default_factory=list)

    def to_markdown(self) -> str:
        """将执行过程格式化为可读的Markdown。"""
        lines = ["### Agent 执行过程\n"]
        for step in self.steps:
            status = "✓" if step.success else "✗"
            lines.append(f"**Step {step.step_num}** [{step.tool_name}] {status}")
            lines.append(f"- 思考: {step.reasoning}")
            if step.output:
                output_preview = step.output[:200] + "..." if len(step.output) > 200 else step.output
                lines.append(f"- 结果: {output_preview}")
            lines.append(f"- 耗时: {step.elapsed:.1f}s\n")
        if self.final_summary:
            lines.append(f"### 总结\n{self.final_summary}")
        return "\n".join(lines)


class DataAgent:
    """
    数据处理AI Agent（集成RAG）。

    核心能力:
    1. 将自然语言指令翻译为可执行的pandas/matplotlib代码
    2. RAG增强：从知识库检索相似任务的参考代码，注入prompt提升准确率
    3. 代码执行失败时分析错误并生成修正代码
    4. 根据执行结果生成数据分析总结报告
    5. 维护对话上下文，支持多轮连续处理
    """

    def __init__(self, api_key: str = None, base_url: str = None, rag_kb=None):
        """
        初始化Agent。

        Args:
            api_key: DeepSeek API密钥
            base_url: API基础URL
            rag_kb: RAG知识库实例（可选，注入后启用检索增强）
        """
        self.client = OpenAI(
            api_key=api_key or config.DEEPSEEK_API_KEY,
            base_url=base_url or config.DEEPSEEK_BASE_URL,
        )
        self.model = config.DEEPSEEK_MODEL
        self.rag_kb = rag_kb  # RAG知识库

        # 对话历史（多轮记忆）
        self.messages: List[Dict[str, str]] = []

        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        return """你是一个专业的数据处理AI助手。你的任务是将用户的自然语言指令转换为可执行的Python代码（基于pandas、matplotlib、numpy）。

## 核心规则

1. **只返回可执行的Python代码**，代码用```python ```包裹
2. 数据已经加载到变量 `df` 中（pandas DataFrame），直接使用即可
3. 处理后的数据必须保存回 `df` 变量（即 `df = ...`）
4. 需要绘图时使用 matplotlib，代码中调用 `plt.tight_layout()` 和 `plt.show()`
5. 输出重要中间结果用 `print()` 打印
6. 代码必须完整、可独立执行，不要省略步骤
7. 如果用户指令不明确，给出你认为最合理的实现并用print说明你的假设
8. 不要使用任何文件读写操作，不要import白名单以外的模块
9. 如果知识库中提供了参考代码，请基于参考代码适配到当前数据结构，不要凭空编造API

## 输出格式要求

每次只返回：
1. 简短的思路说明（1-2句话）
2. Python代码块
不要返回多余的解释文字。"""

    def _call_api(
        self, messages: List[Dict[str, str]], temperature: float = 0.3
    ) -> str:
        """调用 DeepSeek API，失败时抛出清晰错误。"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=4096,
            )
            return response.choices[0].message.content
        except Exception as e:
            error_type = type(e).__name__
            if "auth" in str(e).lower() or "api_key" in str(e).lower():
                raise RuntimeError(f"API认证失败，请检查DEEPSEEK_API_KEY是否正确: {e}")
            elif "rate" in str(e).lower() or "limit" in str(e).lower():
                raise RuntimeError(f"API请求频率超限，请稍后重试: {e}")
            elif "timeout" in str(e).lower() or "connect" in str(e).lower():
                raise RuntimeError(f"API网络连接失败，请检查网络: {e}")
            else:
                raise RuntimeError(f"API调用失败({error_type}): {e}")

    def _get_rag_context(self, user_instruction: str) -> str:
        """
        从RAG知识库检索参考代码。

        Args:
            user_instruction: 用户指令

        Returns:
            str: RAG上下文文本，未启用RAG时返回空字符串
        """
        if self.rag_kb is None:
            return ""
        try:
            return self.rag_kb.build_rag_context(user_instruction)
        except Exception:
            return ""

    def generate_code(
        self, user_instruction: str, data_summary: str
    ) -> str:
        """
        根据用户指令生成代码，注入RAG参考上下文。

        Args:
            user_instruction: 自然语言指令
            data_summary: 数据集摘要

        Returns:
            str: LLM回复（含代码块）
        """
        # RAG 检索
        rag_context = self._get_rag_context(user_instruction)

        # 构建用户消息
        user_message = f"""用户指令: {user_instruction}

当前数据集信息:
{data_summary}

{rag_context}

请根据上述指令和数据信息，生成可执行的Python代码。
如果提供了参考代码，请根据实际列名和数据结构进行适配。"""

        self.messages.append({"role": "user", "content": user_message})

        reply = self._call_api(
            [{"role": "system", "content": self.system_prompt}]
            + self.messages
        )

        self.messages.append({"role": "assistant", "content": reply})
        return reply

    def fix_code(
        self,
        original_instruction: str,
        failed_code: str,
        error_message: str,
        data_summary: str = "",
    ) -> str:
        """代码执行失败时，LLM分析错误并返回修正后的代码。"""
        fix_message = f"""之前的代码执行出错了，请分析错误并返回修正后的完整代码。

原始指令: {original_instruction}

执行失败的代码:
```python
{failed_code}
```

错误信息:
{error_message}

{f'数据信息: {data_summary}' if data_summary else ''}

请直接返回修正后的完整Python代码（用```python ```包裹）。"""

        self.messages.append({"role": "user", "content": fix_message})

        reply = self._call_api(
            [{"role": "system", "content": self.system_prompt}]
            + self.messages
        )

        self.messages.append({"role": "assistant", "content": reply})
        return reply

    def generate_report(
        self,
        user_instruction: str,
        code: str,
        output: str,
        has_figures: bool,
    ) -> str:
        """根据执行结果生成数据分析总结报告。"""
        report_prompt = f"""基于以下数据处理操作的结果，请生成一份简洁的中文数据分析总结报告。

用户指令: {user_instruction}

执行的代码:
```python
{code}
```

代码输出:
{output if output else "(无文本输出)"}

生成图表: {"是" if has_figures else "否"}

请按以下结构输出报告（使用markdown格式）：

### 处理概述
（简述做了什么操作）

### 关键发现
（列出2-4个关键数据发现）

### 数据质量
（处理后的数据状态说明）

### 建议
（基于分析结果给出1-2条建议）
"""
        reply = self._call_api(
            [
                {"role": "system", "content": "你是一位专业的数据分析师，请用中文生成结构化的数据分析报告。"},
                {"role": "user", "content": report_prompt},
            ],
            temperature=0.5,
        )
        return reply

    def generate_anomaly_report(self, anomaly_summary: str, data_summary: str) -> str:
        """
        让LLM基于异常检测结果生成详细的中文分析解读。

        Args:
            anomaly_summary: 异常检测结果文本
            data_summary: 数据摘要

        Returns:
            str: LLM生成的异常分析解读
        """
        prompt = f"""以下是对数据集的自动异常检测结果。请用中文生成一份解读报告，重点说明：
1. 最严重的数据质量问题是什么
2. 这些异常可能的原因
3. 推荐的修复优先级和具体操作步骤

异常检测结果:
{anomaly_summary}

数据集信息:
{data_summary}

请用markdown格式输出，语言简洁专业。"""

        return self._call_api(
            [
                {"role": "system", "content": "你是数据质量分析专家，擅长解读异常检测结果并给出修复建议。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )

    def run_with_tools(
        self,
        user_instruction: str,
        data_summary: str,
        tool_executor,
        max_steps: int = 10,
    ) -> AgentPlanResult:
        """
        ReAct 工具调用链：Agent 自动规划任务，选择工具执行，观察结果，直到任务完成。

        流程：
          1. 将用户指令 + 数据信息 + 工具定义发送给 LLM
          2. LLM 返回 function_call（选择工具 + 参数）
          3. 执行工具，获取结果
          4. 将结果作为 tool message 回传 LLM
          5. LLM 决定下一步（继续调用工具 or 调用 task_complete）
          6. 最多执行 max_steps 步

        Args:
            user_instruction: 用户自然语言指令
            data_summary: 数据摘要
            tool_executor: ToolExecutor 实例
            max_steps: 最大工具调用步数

        Returns:
            AgentPlanResult: 完整执行结果
        """
        from agent_tools import AGENT_TOOLS

        plan_result = AgentPlanResult()
        start_time = time.time()

        # 构建初始消息
        rag_context = self._get_rag_context(user_instruction)

        system_msg = (
            "你是一个专业的数据分析AI助手。你可以使用以下工具完成任务：\n"
            "- execute_pandas_code: 执行pandas/plotly代码\n"
            "- run_anomaly_detection: 数据异常检测\n"
            "- query_database: 查询数据库\n"
            "- join_tables: 多表关联\n"
            "- generate_chart: 生成交互式图表\n"
            "- task_complete: 标记任务完成并给出总结\n\n"
            "请根据用户指令自主规划执行步骤，逐步调用工具完成任务。"
            "如果任务简单（如剔除空值），直接用execute_pandas_code一步完成即可。"
            "如果任务复杂（如从数据库取数→异常检测→关联分析→绘图），按顺序调用多个工具。\n"
            "重要：完成所有操作后必须调用task_complete总结结果。"
        )

        user_msg = f"""用户指令: {user_instruction}

当前数据信息:
{data_summary}

{rag_context}

请规划并执行任务。"""

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        # ReAct 循环
        for step_num in range(1, max_steps + 1):
            step_start = time.time()

            # 调用 LLM（带 tools 定义）
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=AGENT_TOOLS,
                    tool_choice="auto",
                    temperature=0.2,
                    max_tokens=4096,
                )
            except Exception as e:
                # API 不支持 tools 时，回退到普通模式
                plan_result.steps.append(AgentStep(
                    step_num=step_num, tool_name="error",
                    reasoning="", arguments={},
                    output=f"API调用失败: {e}", success=False,
                ))
                break

            msg = response.choices[0].message

            # LLM 选择调用工具
            if msg.tool_calls:
                for tool_call in msg.tool_calls:
                    func_name = tool_call.function.name
                    try:
                        func_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        func_args = {}

                    reasoning = func_args.pop("reasoning", "")

                    # 执行工具
                    tool_result = tool_executor.execute(func_name, func_args)

                    step = AgentStep(
                        step_num=step_num,
                        tool_name=func_name,
                        reasoning=reasoning,
                        arguments=func_args,
                        output=tool_result.output,
                        success=tool_result.success,
                        figures=tool_result.figures,
                        result_df=tool_result.result_df,
                        elapsed=round(time.time() - step_start, 2),
                    )
                    plan_result.steps.append(step)
                    plan_result.all_figures.extend(tool_result.figures)

                    # task_complete 标记结束
                    if func_name == "task_complete":
                        plan_result.final_summary = func_args.get("summary", "")
                        break

                    # 将工具结果作为 tool message 回传 LLM
                    messages.append({"role": "assistant", "tool_calls": [tool_call]})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result.output[:2000],  # 截断防token爆炸
                    })

                # 如果最后一步是 task_complete，跳出循环
                if plan_result.steps and plan_result.steps[-1].tool_name == "task_complete":
                    break

            else:
                # LLM 没有选择工具，直接返回文本（作为总结）
                plan_result.final_summary = msg.content or ""
                break

        plan_result.total_elapsed = round(time.time() - start_time, 2)
        return plan_result

    def clear_history(self):
        """清空对话历史。"""
        self.messages = []

    def get_history(self) -> List[Dict[str, str]]:
        """获取当前对话历史。"""
        return self.messages.copy()

    def load_history(self, messages: List[Dict[str, str]]):
        """加载历史对话记录。"""
        self.messages = messages.copy()
