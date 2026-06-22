# Plotly 交互式图表模块
# 替代 matplotlib 静态图表，提供可缩放、悬停提示、动态筛选的交互体验
#
# 设计思路：
#   1. 提供高层 API（一行代码生成图表），供 LLM 生成的代码直接调用
#   2. LLM 系统提示词中引导使用 plotly 而非 matplotlib
#   3. Streamlit 使用 st.plotly_chart() 渲染交互式图表

import pandas as pd
import numpy as np
from typing import Optional, List


def _try_import():
    """延迟导入 plotly，未安装时给出清晰报错。"""
    try:
        import plotly.express as px
        import plotly.graph_objects as go
        import plotly.figure_factory as ff
        return px, go, ff
    except ImportError:
        raise ImportError(
            "plotly 未安装，请运行: pip install plotly"
        )


# ============================================================
# 高层 API：LLM 代码中可直接调用的函数
# ============================================================

def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str = None,
    title: str = "",
    orientation: str = "v",
    top_n: int = None,
):
    """
    交互式柱状图。

    Args:
        df: 数据框
        x: X轴列名
        y: Y轴列名
        color: 分组/颜色列（可选）
        title: 图表标题
        orientation: 'v'=垂直, 'h'=水平
        top_n: 只显示前N个（按y降序）
    """
    px, go, _ = _try_import()
    plot_df = df.copy()
    if top_n:
        plot_df = plot_df.nlargest(top_n, y)

    fig = px.bar(
        plot_df, x=x, y=y, color=color,
        title=title or f"{y} by {x}",
        orientation=orientation,
        text_auto=".2s",
    )
    fig.update_layout(template="plotly_white", hovermode="x unified")
    return fig


def line_chart(
    df: pd.DataFrame,
    x: str,
    y: str | List[str],
    color: str = None,
    title: str = "",
    markers: bool = True,
):
    """
    交互式折线图，支持多Y列叠加。

    Args:
        df: 数据框
        x: X轴列名
        y: Y轴列名或列名列表
        color: 分组列
        title: 标题
        markers: 是否显示数据点
    """
    px, go, _ = _try_import()
    fig = px.line(
        df, x=x, y=y, color=color,
        title=title or f"趋势图",
        markers=markers,
    )
    fig.update_layout(template="plotly_white", hovermode="x unified")
    return fig


def scatter_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str = None,
    size: str = None,
    hover_data: List[str] = None,
    title: str = "",
    trendline: str = None,
):
    """
    交互式散点图，可选OLS趋势线。

    Args:
        trendline: "ols" 添加线性趋势线, None 不添加
    """
    px, go, _ = _try_import()
    fig = px.scatter(
        df, x=x, y=y, color=color, size=size,
        hover_data=hover_data or [],
        title=title or f"{y} vs {x}",
        trendline=trendline,
    )
    fig.update_layout(template="plotly_white")
    return fig


def pie_chart(
    df: pd.DataFrame,
    names: str,
    values: str,
    title: str = "",
    hole: float = 0,
):
    """
    交互式饼图/环形图。

    Args:
        names: 分类列
        values: 数值列
        hole: 中心镂空比例(0=饼图, 0.4=环形图)
    """
    px, go, _ = _try_import()
    agg = df.groupby(names)[values].sum().reset_index()
    fig = px.pie(
        agg, names=names, values=values,
        title=title or f"{values} 分布",
        hole=hole,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(template="plotly_white")
    return fig


def heatmap(
    df: pd.DataFrame,
    title: str = "",
    annot: bool = True,
    colorscale: str = "RdBu_r",
):
    """
    交互式热力图（常用于相关性矩阵）。

    Args:
        df: 数值型DataFrame（通常是.corr()的结果）
        annot: 是否在格子中显示数值
    """
    px, go, _ = _try_import()

    z = df.values
    x = df.columns.tolist()
    y = df.index.tolist()

    text = [[f"{v:.2f}" for v in row] for row in z] if annot else None

    fig = go.Figure(data=go.Heatmap(
        z=z, x=x, y=y,
        text=text, texttemplate="%{text}" if annot else None,
        colorscale=colorscale,
        zmid=0,
        hovertemplate="%{x} × %{y}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=title or "热力图",
        template="plotly_white",
        height=max(400, len(y) * 30 + 100),
        width=max(500, len(x) * 30 + 150),
    )
    return fig


def histogram(
    df: pd.DataFrame,
    column: str,
    bins: int = 30,
    color: str = None,
    title: str = "",
):
    """交互式直方图（分布图）。"""
    px, go, _ = _try_import()
    fig = px.histogram(
        df, x=column, color=color, nbins=bins,
        title=title or f"{column} 分布",
        marginal="box",  # 顶部显示箱线图
    )
    fig.update_layout(template="plotly_white", bargap=0.05)
    return fig


def box_chart(
    df: pd.DataFrame,
    x: str = None,
    y: str = None,
    color: str = None,
    title: str = "",
):
    """交互式箱线图。"""
    px, go, _ = _try_import()
    fig = px.box(
        df, x=x, y=y, color=color,
        title=title or "箱线图",
        points="outliers",  # 只显示离群点
    )
    fig.update_layout(template="plotly_white")
    return fig


def multi_table_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str | List[str],
    how: str = "inner",
    suffixes: tuple = ("_left", "_right"),
) -> pd.DataFrame:
    """
    多表关联（SQL式JOIN），封装 pd.merge。

    Args:
        left: 左表
        right: 右表
        on: 关联键（列名或列名列表）
        how: join类型 ("inner", "left", "right", "outer")
        suffixes: 重复列名后缀

    Returns:
        pd.DataFrame: 关联后的数据框
    """
    return pd.merge(left, right, on=on, how=how, suffixes=suffixes)


# ============================================================
# 工具函数：导出图表为图片（供ZIP打包使用）
# ============================================================
def export_plotly_fig_to_image(fig, path: str = None, format: str = "png", width: int = 1000, height: int = 600):
    """
    将 Plotly 图表导出为静态图片（需要 kaleido 库）。
    如果 kaleido 未安装，返回 None（不阻断主流程）。
    """
    try:
        if path:
            fig.write_image(path, format=format, width=width, height=height)
            return path
        else:
            return fig.to_image(format=format, width=width, height=height)
    except Exception:
        return None
