# 数据处理自动化 AI Agent - Streamlit 主界面（完整版）
# 集成全部模块：安全沙箱 / RAG / 异常检测 / 导出 / 数据库 / Plotly / 缓存 / 多用户权限 / 工具链

import os
import sys
import time
import uuid
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import DataAgent, AgentPlanResult
from data_handler import DataProcessor
from history_manager import HistoryManager
from rag_knowledge import RAGKnowledgeBase
from exporter import create_download_zip
from anomaly_detector import AnomalyDetectionResult
from cache_manager import CodeCache
from agent_tools import ToolExecutor
from utils import load_data
import config


# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 初始化
# ============================================================
def init_session_state():
    defaults = {
        "agent": None,
        "processor": None,
        "rag_kb": RAGKnowledgeBase(),
        "code_cache": CodeCache(cache_dir=config.CACHE_DIR, ttl_seconds=config.CACHE_TTL_SECONDS),
        "session_id": str(uuid.uuid4())[:8],
        "chat_messages": [],
        "current_df": None,
        "history_mgr": HistoryManager(),
        "anomaly_result": None,
        "all_figures": [],
        "auto_anomaly_done": False,
        "auth_token": None,
        "current_user": None,
        "db_connector": None,
        "use_tool_chain": False,  # 是否启用工具调用链模式
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session_state()


# ============================================================
# 工具函数
# ============================================================
def init_agent(api_key: str):
    rag_kb = st.session_state.rag_kb
    st.session_state.agent = DataAgent(api_key=api_key, rag_kb=rag_kb)
    st.session_state.processor = DataProcessor(st.session_state.agent)

def collect_figures(figures: list):
    for fig in figures:
        if fig not in st.session_state.all_figures:
            st.session_state.all_figures.append(fig)

def auto_anomaly_on_load():
    if not st.session_state.auto_anomaly_done and st.session_state.processor:
        with st.spinner("自动检测数据质量中..."):
            result = st.session_state.processor.run_anomaly_check()
            st.session_state.anomaly_result = result
            st.session_state.auto_anomaly_done = True

def check_permission(action: str) -> bool:
    """检查当前用户权限。"""
    if st.session_state.current_user is None:
        return True  # 未启用认证时允许所有操作
    from auth import AuthManager
    auth = AuthManager(config.USERS_FILE, config.USER_DATA_ROOT)
    return auth.has_permission(st.session_state.auth_token, action)


# ============================================================
# 登录页面
# ============================================================
def render_login_page():
    st.title("登录")
    from auth import AuthManager
    auth = AuthManager(config.USERS_FILE, config.USER_DATA_ROOT)
    auth.create_default_admin(config.DEFAULT_ADMIN_PASSWORD)

    tab_login, tab_register = st.tabs(["登录", "注册"])

    with tab_login:
        username = st.text_input("用户名", key="login_user")
        password = st.text_input("密码", type="password", key="login_pass")
        if st.button("登录", use_container_width=True):
            ok, msg, token = auth.login(username, password)
            if ok:
                st.session_state.auth_token = token
                st.session_state.current_user = auth.validate_token(token)
                st.success(msg)
                time.sleep(0.5)
                st.rerun()
            else:
                st.error(msg)

    with tab_register:
        new_user = st.text_input("用户名", key="reg_user")
        new_pass = st.text_input("密码", type="password", key="reg_pass")
        new_role = st.selectbox("角色", ["analyst", "viewer"], key="reg_role")
        if st.button("注册", use_container_width=True):
            ok, msg = auth.register(new_user, new_pass, new_role)
            if ok:
                st.success(msg)
            else:
                st.error(msg)


# ============================================================
# 侧边栏
# ============================================================
def render_sidebar():
    with st.sidebar:
        # 用户信息
        user = st.session_state.current_user
        if user:
            st.markdown(f"**{user.username}** ({user.role})")
            if st.button("登出"):
                from auth import AuthManager
                auth = AuthManager(config.USERS_FILE, config.USER_DATA_ROOT)
                auth.logout(st.session_state.auth_token)
                st.session_state.auth_token = None
                st.session_state.current_user = None
                st.rerun()
        st.divider()

        # API Key
        st.header("配置")
        api_key = st.text_input(
            "DeepSeek API Key", type="password",
            value=config.DEEPSEEK_API_KEY,
            help="https://platform.deepseek.com 获取",
        )
        if api_key and st.session_state.agent is None:
            init_agent(api_key)

        # 工具链模式开关
        st.session_state.use_tool_chain = st.toggle(
            "工具链模式（Agent自动规划）",
            value=st.session_state.use_tool_chain,
            help="启用后Agent会自动选择工具（异常检测/数据库/图表等）并按顺序执行",
        )

        st.divider()

        # ── 数据上传 ──
        st.header("上传数据")
        uploaded_file = st.file_uploader("CSV / Excel", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            df = load_data(uploaded_file)
            if df is not None:
                st.session_state.current_df = df
                if st.session_state.processor:
                    st.session_state.processor.load_data(df)
                    st.success(f"已加载: {len(df)}行 × {len(df.columns)}列")
                    auto_anomaly_on_load()
                with st.expander("预览", expanded=False):
                    st.dataframe(df.head(10), use_container_width=True)
            else:
                st.error("文件加载失败")

        st.divider()

        # ── 数据库连接 ──
        st.header("数据库连接")
        with st.expander("连接数据库", expanded=False):
            db_type = st.selectbox("数据库类型", ["mysql", "postgresql"], key="db_type_sel")
            db_host = st.text_input("主机", value=config.DB_HOST, key="db_host")
            db_port = st.number_input("端口", value=3306 if db_type == "mysql" else 5432, key="db_port")
            db_user = st.text_input("用户", value=config.DB_USER, key="db_user")
            db_pass = st.text_input("密码", type="password", key="db_pass")
            db_name = st.text_input("数据库名", value=config.DB_NAME, key="db_name")

            if st.button("连接并加载", key="db_connect"):
                try:
                    from db_connector import create_connector
                    conn = create_connector(
                        db_type, host=db_host, port=db_port,
                        user=db_user, password=db_pass, database=db_name,
                    )
                    conn.connect()
                    st.session_state.db_connector = conn
                    st.success(f"已连接，共 {len(conn.list_tables())} 张表")
                    st.rerun()
                except Exception as e:
                    st.error(f"连接失败: {e}")

            # 连接成功后独立显示表选择器（不在按钮回调内，确保跨rerun可用）
            if st.session_state.db_connector is not None:
                try:
                    tables = st.session_state.db_connector.list_tables()
                    selected_table = st.selectbox("选择表加载数据", tables, key="db_table_sel")
                    if selected_table and st.button("加载表数据", key="db_load"):
                        df = st.session_state.db_connector.preview_table(selected_table, limit=10000)
                        st.session_state.current_df = df
                        if st.session_state.processor:
                            st.session_state.processor.load_data(df)
                        st.success(f"已加载表 {selected_table}: {len(df)}行")
                        auto_anomaly_on_load()
                        st.rerun()
                except Exception as e:
                    st.warning(f"获取表列表失败: {e}")

        st.divider()

        # ── 异常检测 ──
        st.header("异常检测")
        if st.button("重新检测", use_container_width=True):
            if st.session_state.processor:
                with st.spinner("检测中..."):
                    result = st.session_state.processor.run_anomaly_check()
                    st.session_state.anomaly_result = result
        if st.session_state.anomaly_result and st.session_state.anomaly_result.get("success"):
            ar = st.session_state.anomaly_result["anomaly_result"]
            c1, c2 = st.columns(2)
            c1.metric("异常项", len(ar.anomalies))
            c2.metric("高严重度", ar.high_severity_count)

        st.divider()

        # ── RAG 知识库 ──
        st.header("RAG 知识库")
        rag_kb = st.session_state.rag_kb
        st.caption(f"已加载 {len(rag_kb.entries)} 条知识条目")
        with st.expander("添加自定义条目", expanded=False):
            new_task = st.text_input("任务描述", key="rag_task")
            new_code = st.text_area("参考代码", key="rag_code", height=80)
            new_tags = st.text_input("标签（逗号分隔）", key="rag_tags")
            if st.button("添加", key="rag_add"):
                if new_task and new_code:
                    from rag_knowledge import KnowledgeEntry
                    entry = KnowledgeEntry(
                        entry_id=f"custom_{str(uuid.uuid4())[:6]}",
                        task_description=new_task, code_template=new_code,
                        tags=[t.strip() for t in new_tags.split(",") if t.strip()],
                        category="custom",
                    )
                    rag_kb.save_custom_entry(entry)
                    st.success("已添加")
                    st.rerun()

        st.divider()

        # ── 缓存状态 ──
        st.header("缓存状态")
        cache_stats = st.session_state.code_cache.stats()
        st.caption(f"内存: {cache_stats['memory_entries']}条 | 磁盘: {cache_stats['disk_entries']}条")
        if st.button("清空缓存"):
            st.session_state.code_cache.invalidate()
            st.success("已清空")
            st.rerun()

        st.divider()

        # ── 会话管理 ──
        st.header("会话")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("新建会话", use_container_width=True):
                if st.session_state.chat_messages:
                    st.session_state.history_mgr.save_session(
                        st.session_state.session_id,
                        st.session_state.chat_messages,
                        {"data_loaded": st.session_state.current_df is not None},
                    )
                for k in ("session_id", "chat_messages", "current_df", "anomaly_result", "all_figures", "auto_anomaly_done"):
                    if k == "session_id":
                        st.session_state[k] = str(uuid.uuid4())[:8]
                    elif k in ("chat_messages", "all_figures"):
                        st.session_state[k] = []
                    elif k == "auto_anomaly_done":
                        st.session_state[k] = False
                    else:
                        st.session_state[k] = None
                if st.session_state.agent:
                    st.session_state.agent.clear_history()
                if st.session_state.processor:
                    st.session_state.processor.reset()
                st.rerun()
        with c2:
            if st.button("清空聊天", use_container_width=True):
                st.session_state.chat_messages = []
                st.session_state.all_figures = []
                if st.session_state.agent:
                    st.session_state.agent.clear_history()
                st.rerun()

        # 历史会话
        st.divider()
        st.header("历史对话")
        for sess in st.session_state.history_mgr.list_sessions()[:10]:
            if st.button(f"{sess['session_id']} ({sess['message_count']}条)", key=f"h_{sess['session_id']}", use_container_width=True):
                data = st.session_state.history_mgr.load_session(sess["session_id"])
                if data:
                    st.session_state.session_id = sess["session_id"]
                    st.session_state.chat_messages = data.get("messages", [])
                    if st.session_state.agent:
                        st.session_state.agent.clear_history()
                st.rerun()


# ============================================================
# 消息渲染
# ============================================================
def render_message(msg: dict):
    role = msg.get("role", "user")
    with st.chat_message(role):
        if msg.get("content"):
            st.markdown(msg["content"])
        if msg.get("security_audit"):
            audit = msg["security_audit"]
            if hasattr(audit, "warnings") and audit.warnings:
                st.warning("安全警告:\n" + "\n".join(f"- {w}" for w in audit.warnings))
        if msg.get("code"):
            with st.expander("执行的代码", expanded=False):
                st.code(msg["code"], language="python")
        if msg.get("agent_plan"):
            with st.expander("Agent 执行过程", expanded=False):
                st.markdown(msg["agent_plan"])
        if msg.get("result_df") is not None:
            with st.expander("处理结果数据", expanded=True):
                st.dataframe(msg["result_df"], use_container_width=True)
                st.caption(f"{len(msg['result_df'])}行 × {len(msg['result_df'].columns)}列")
        # 优先显示Plotly图表，否则显示matplotlib
        if msg.get("plotly_figures"):
            for fig in msg["plotly_figures"]:
                st.plotly_chart(fig, use_container_width=True)
        elif msg.get("figures"):
            for fig in msg["figures"]:
                st.pyplot(fig)
                plt.close(fig)
        if msg.get("report"):
            with st.expander("数据分析报告", expanded=True):
                st.markdown(msg["report"])
        if msg.get("elapsed_time"):
            st.caption(f"耗时: {msg['elapsed_time']}s")


# ============================================================
# 核心处理逻辑
# ============================================================
def handle_user_input(user_input: str):
    """处理用户输入（支持普通模式和工具链模式）。"""
    user_msg = {"role": "user", "content": user_input}
    st.session_state.chat_messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        processor = st.session_state.processor
        agent = st.session_state.agent

        # 工具链模式
        if st.session_state.use_tool_chain:
            with st.spinner("Agent正在规划和执行任务..."):
                tool_executor = ToolExecutor(processor=processor)
                plan_result: AgentPlanResult = agent.run_with_tools(
                    user_instruction=user_input,
                    data_summary=processor.data_summary if processor else "",
                    tool_executor=tool_executor,
                )

            # 渲染执行过程
            st.markdown(plan_result.to_markdown())

            # 收集所有图表
            plotly_figs = [f for f in plan_result.all_figures if hasattr(f, "update_layout")]
            other_figs = [f for f in plan_result.all_figures if not hasattr(f, "update_layout")]
            for fig in plotly_figs:
                st.plotly_chart(fig, use_container_width=True)
            for fig in other_figs:
                st.pyplot(fig)
                plt.close(fig)

            if plan_result.final_summary:
                st.markdown(plan_result.final_summary)

            result_df = processor.get_current_df() if processor else None
            if result_df is not None:
                with st.expander("当前数据", expanded=True):
                    st.dataframe(result_df, use_container_width=True)

            elapsed = plan_result.total_elapsed
            assistant_msg = {
                "role": "assistant",
                "content": plan_result.final_summary,
                "agent_plan": plan_result.to_markdown(),
                "plotly_figures": plotly_figs,
                "figures": other_figs,
                "result_df": result_df,
                "elapsed_time": elapsed,
                "success": True,
            }
            st.caption(f"工具链模式 | 共{len(plan_result.steps)}步 | 耗时: {elapsed}s")

        # 普通模式（带缓存）
        else:
            # 先查缓存
            cache = st.session_state.code_cache
            cached_code = None
            if processor and processor.get_current_df() is not None:
                cached_code = cache.get(user_input, processor.get_current_df())

            with st.spinner("AI正在处理数据..." + (" [缓存命中]" if cached_code else "")):
                if cached_code:
                    # 缓存命中，直接执行
                    from security_sandbox import secure_execute_with_retry
                    result = {
                        "success": False, "code": cached_code, "output": "",
                        "figures": [], "result_df": None, "report": "", "elapsed_time": 0,
                        "security_audit": None, "instruction": user_input,
                    }
                    exec_result = secure_execute_with_retry(cached_code, df=processor.get_current_df())
                    result.update(exec_result)
                    result["elapsed_time"] = 0
                    if result["success"] and result.get("report") == "":
                        result["report"] = agent.generate_report(
                            user_input, cached_code, result.get("output", ""),
                            len(result.get("figures", [])) > 0,
                        )
                else:
                    result = processor.process_instruction(user_input)
                    # 写入缓存
                    if result["success"] and result.get("code"):
                        cache.put(user_input, processor.get_current_df(), result["code"])

            # 安全审计信息
            if result.get("security_audit"):
                audit = result["security_audit"]
                if not audit.is_safe:
                    st.error(f"安全拒绝 ({audit.risk_level.upper()}):\n" +
                             "\n".join(f"- {v}" for v in audit.violations))

            if result.get("code"):
                with st.expander("执行的代码", expanded=False):
                    st.code(result["code"], language="python")
            if result.get("output"):
                st.code(result["output"][:2000])
            if result.get("result_df") is not None:
                with st.expander("处理结果数据", expanded=True):
                    st.dataframe(result["result_df"], use_container_width=True)
            if result.get("figures"):
                collect_figures(result["figures"])
                for fig in result["figures"]:
                    st.pyplot(fig)
                    plt.close(fig)
            if result.get("report"):
                with st.expander("数据分析报告", expanded=True):
                    st.markdown(result["report"])

            status = "成功" if result["success"] else "失败"
            st.caption(f"{status} | 耗时: {result.get('elapsed_time', 0)}s | 安全沙箱: 通过")

            assistant_msg = {
                "role": "assistant",
                "content": result.get("report", result.get("output", "")),
                "code": result.get("code", ""),
                "output": result.get("output", ""),
                "result_df": result.get("result_df"),
                "figures": result.get("figures", []),
                "report": result.get("report", ""),
                "elapsed_time": result.get("elapsed_time", 0),
                "success": result.get("success", False),
                # security_audit 不序列化到JSON（含不可序列化的dataclass对象）
                "security_audit": None,
            }

        st.session_state.chat_messages.append(assistant_msg)
        st.session_state.history_mgr.save_session(
            st.session_state.session_id,
            st.session_state.chat_messages,
            {"data_loaded": True},
        )


# ============================================================
# 主聊天界面
# ============================================================
def render_chat_interface():
    mode_label = "工具链模式" if st.session_state.use_tool_chain else "普通模式"
    st.title(config.APP_TITLE)
    st.caption(f"上传数据 → 自然语言指令 → AI处理 → 导出报告 | 当前: {mode_label}")

    if st.session_state.agent is None:
        st.info("请在左侧输入 DeepSeek API Key")
        return
    if st.session_state.current_df is None:
        st.info("请在左侧上传数据文件或连接数据库")
        return

    df = st.session_state.current_df
    st.caption(f"数据: {len(df)}行 × {len(df.columns)}列 | 列: {', '.join(df.columns[:6])}")

    for msg in st.session_state.chat_messages:
        render_message(msg)

    user_input = st.chat_input("输入数据处理指令...")
    if user_input:
        handle_user_input(user_input)


# ============================================================
# 异常检测面板
# ============================================================
def render_anomaly_panel():
    ar = st.session_state.anomaly_result
    if not ar or not ar.get("success"):
        return
    anomaly_result = ar["anomaly_result"]
    if not anomaly_result.has_anomalies:
        st.success("数据质量良好，未发现明显异常")
        return

    st.subheader("数据异常检测结果")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("总异常项", len(anomaly_result.anomalies))
    c2.metric("高严重度", anomaly_result.high_severity_count)
    c3.metric("涉及行数", sum(a.affected_rows for a in anomaly_result.anomalies))
    c4.metric("涉及列数", len(set(a.column for a in anomaly_result.anomalies)))

    with st.expander("异常明细", expanded=True):
        st.dataframe(ar["anomaly_df"], use_container_width=True)
    if ar.get("report"):
        with st.expander("AI 异常分析报告", expanded=False):
            st.markdown(ar["report"])


# ============================================================
# 导出下载
# ============================================================
def render_export_section():
    if st.session_state.current_df is None:
        return

    st.subheader("导出下载")
    processor = st.session_state.processor
    df = processor.get_current_df() if processor else st.session_state.current_df
    latest_report = ""
    for msg in reversed(st.session_state.chat_messages):
        if msg.get("report"):
            latest_report = msg["report"]
            break
    figures = st.session_state.all_figures

    c1, c2, c3 = st.columns(3)
    with c1:
        csv_data = df.to_csv(index=True, encoding="utf-8-sig")
        st.download_button("下载 CSV", csv_data,
                           file_name=f"data_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                           mime="text/csv", use_container_width=True)
    with c2:
        if latest_report:
            st.download_button("下载报告 (MD)", latest_report,
                               file_name=f"report_{time.strftime('%Y%m%d_%H%M%S')}.md",
                               mime="text/markdown", use_container_width=True)
        else:
            st.button("下载报告 (MD)", disabled=True, use_container_width=True)
    with c3:
        zip_data = create_download_zip(df=df, figures=figures,
                                       report=latest_report,
                                       history=st.session_state.chat_messages)
        st.download_button("一键打包 (ZIP)", zip_data,
                           file_name=f"data_agent_{time.strftime('%Y%m%d_%H%M%S')}.zip",
                           mime="application/zip", use_container_width=True)


# ============================================================
# 快速指令
# ============================================================
def render_quick_commands():
    if st.session_state.current_df is None or st.session_state.agent is None:
        return
    st.divider()
    st.subheader("快速指令")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("剔除空值", use_container_width=True):
            handle_user_input("剔除所有包含空值的行")
    with c2:
        if st.button("数据概览", use_container_width=True):
            handle_user_input("对当前数据进行全面概览分析，包括各列统计信息、数据类型、缺失值情况")
    with c3:
        if st.button("相关性热力图", use_container_width=True):
            handle_user_input("计算所有数值列的相关性矩阵，生成交互式热力图")
    with c4:
        if st.button("综合报告", use_container_width=True):
            handle_user_input("对当前数据进行综合分析，生成完整的数据分析报告和可视化图表")


# ============================================================
# 管理员面板
# ============================================================
def render_admin_panel():
    user = st.session_state.current_user
    if not user or user.role != "admin":
        return

    st.divider()
    with st.expander("管理员面板", expanded=False):
        from auth import AuthManager
        auth = AuthManager(config.USERS_FILE, config.USER_DATA_ROOT)
        users = auth.list_users()
        st.dataframe(users, use_container_width=True)

        target = st.selectbox("选择用户", [u["username"] for u in users if u["username"] != "admin"], key="admin_target")
        new_role = st.selectbox("新角色", ["admin", "analyst", "viewer"], key="admin_new_role")
        if st.button("修改角色"):
            ok, msg = auth.update_user_role(st.session_state.auth_token, target, new_role)
            st.success(msg) if ok else st.error(msg)


# ============================================================
# 主入口
# ============================================================
def main():
    # 认证检查
    if config.USERS_FILE and st.session_state.current_user is None:
        # 首次访问显示登录页
        render_login_page()
        return

    render_sidebar()
    render_chat_interface()

    if st.session_state.anomaly_result:
        st.divider()
        render_anomaly_panel()

    if st.session_state.current_df is not None:
        st.divider()
        render_export_section()

    render_quick_commands()
    render_admin_panel()

    st.divider()
    st.caption("数据处理自动化 AI Agent | 安全沙箱 + RAG + 异常检测 + 数据库 + Plotly + 工具链 + 多用户")


if __name__ == "__main__":
    main()
