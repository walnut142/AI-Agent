# 数据导出模块
# 将清洗后数据、分析报告、可视化图表打包成ZIP供下载
#
# 打包内容结构：
#   export_YYYYMMDD_HHMMSS.zip
#   ├── data/
#   │   ├── cleaned_data.csv          # 清洗后数据
#   │   └── cleaned_data.xlsx         # Excel版本（保留格式）
#   ├── reports/
#   │   ├── analysis_report.md        # Markdown格式报告
#   │   └── analysis_report.html      # HTML格式报告（可直接浏览器打开）
#   ├── charts/
#   │   ├── chart_001.png             # 第1张图表
#   │   ├── chart_002.png             # 第2张图表
#   │   └── ...
#   └── summary.txt                   # 打包清单说明

import os
import io
import time
import zipfile
import tempfile
from typing import List, Optional
import pandas as pd
import matplotlib.pyplot as plt
import config


class DataExporter:
    """
    数据导出打包器。
    支持将数据框、图表、报告统一打包为ZIP文件。
    """

    def __init__(self):
        self.export_dir = tempfile.mkdtemp(prefix="data_agent_export_")

    def create_export_zip(
        self,
        df: pd.DataFrame,
        figures: Optional[List] = None,
        report: str = "",
        history: Optional[List[dict]] = None,
    ) -> bytes:
        """
        创建包含全部导出内容的ZIP文件（内存中）。

        Args:
            df: 要导出的数据框
            figures: matplotlib图表对象列表
            report: Markdown格式的分析报告文本
            history: 对话历史（可选，也会打包）

        Returns:
            bytes: ZIP文件的字节内容，可直接用于 st.download_button
        """
        zip_buffer = io.BytesIO()
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            # 1. 打包数据文件
            self._add_data_files(zf, df, timestamp)

            # 2. 打包图表
            chart_count = 0
            if figures:
                chart_count = self._add_chart_files(zf, figures, timestamp)

            # 3. 打包报告
            if report:
                self._add_report_files(zf, report, timestamp)

            # 4. 打包对话历史（可选）
            if history:
                self._add_history_file(zf, history, timestamp)

            # 5. 添加清单说明
            self._add_manifest(zf, df, chart_count, report, history, timestamp)

        zip_buffer.seek(0)
        return zip_buffer.getvalue()

    def _add_data_files(self, zf: zipfile.ZipFile, df: pd.DataFrame, timestamp: str):
        """
        将数据框导出为CSV和Excel两种格式并添加到ZIP。

        Args:
            zf: ZIP文件对象
            df: 数据框
            timestamp: 时间戳字符串
        """
        prefix = f"data/cleaned_{timestamp}"

        # CSV 格式
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=True, encoding="utf-8-sig")  # utf-8-sig 兼容Excel中文
        zf.writestr(f"{prefix}.csv", csv_buffer.getvalue())

        # Excel 格式（需要 openpyxl）
        try:
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name="清洗后数据", index=True)

                # 写入列统计信息到第二个sheet
                desc = df.describe(include="all")
                desc.to_excel(writer, sheet_name="统计摘要")

            zf.writestr(f"{prefix}.xlsx", excel_buffer.getvalue())
        except ImportError:
            pass  # openpyxl 未安装则跳过Excel导出

    def _add_chart_files(
        self, zf: zipfile.ZipFile, figures: list, timestamp: str
    ) -> int:
        """
        将matplotlib图表导出为PNG并添加到ZIP。

        Args:
            zf: ZIP文件对象
            figures: matplotlib Figure对象列表
            timestamp: 时间戳字符串

        Returns:
            int: 成功导出的图表数量
        """
        count = 0
        for i, fig in enumerate(figures):
            try:
                img_buffer = io.BytesIO()
                fig.savefig(
                    img_buffer,
                    format="png",
                    dpi=config.FIGURE_DPI,
                    bbox_inches="tight",
                    facecolor="white",
                )
                img_buffer.seek(0)
                zf.writestr(
                    f"charts/chart_{i + 1:03d}_{timestamp}.png",
                    img_buffer.getvalue(),
                )
                count += 1
            except Exception as e:
                # 某张图表导出失败不影响整体
                zf.writestr(
                    f"charts/chart_{i + 1:03d}_error.txt",
                    f"图表导出失败: {e}",
                )
        return count

    def _add_report_files(self, zf: zipfile.ZipFile, report: str, timestamp: str):
        """
        将分析报告导出为Markdown和HTML两种格式。

        Args:
            zf: ZIP文件对象
            report: Markdown格式报告文本
            timestamp: 时间戳字符串
        """
        # Markdown 格式
        zf.writestr(f"reports/report_{timestamp}.md", report)

        # HTML 格式（简易转换，保留基本样式）
        html_content = self._markdown_to_html(report, timestamp)
        zf.writestr(f"reports/report_{timestamp}.html", html_content)

    def _add_history_file(self, zf: zipfile.ZipFile, history: list, timestamp: str):
        """将对话历史导出为JSON。"""
        import json
        # 序列化时排除不可JSON化的对象（如DataFrame、Figure）
        clean_history = []
        for msg in history:
            clean_msg = {
                k: v for k, v in msg.items()
                if k not in ("result_df", "figures")
            }
            # result_df 转为形状描述
            if "result_df" in msg and msg["result_df"] is not None:
                df = msg["result_df"]
                clean_msg["result_df_info"] = f"{len(df)}行 × {len(df.columns)}列"
            clean_history.append(clean_msg)

        history_json = json.dumps(clean_history, ensure_ascii=False, indent=2)
        zf.writestr(f"history/chat_history_{timestamp}.json", history_json)

    def _add_manifest(
        self, zf: zipfile.ZipFile, df, chart_count, report, history, timestamp
    ):
        """
        生成打包清单文件，列出所有导出内容。
        """
        lines = [
            "=" * 50,
            f"数据处理自动化 AI Agent - 导出清单",
            f"导出时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 50,
            "",
            "文件内容:",
            f"  1. data/   - 清洗后数据 (CSV + Excel)",
            f"     - 行数: {len(df)}, 列数: {len(df.columns)}",
            f"     - 列名: {', '.join(df.columns.tolist()[:10])}",
            "",
            f"  2. charts/ - 可视化图表",
            f"     - 数量: {chart_count} 张",
            f"     - 格式: PNG ({config.FIGURE_DPI} DPI)",
            "",
            f"  3. reports/- 分析报告",
            f"     - 格式: Markdown + HTML" if report else "     - 无报告",
            "",
        ]
        if history:
            lines.append(f"  4. history/ - 对话历史")
            lines.append(f"     - 消息数: {len(history)}")
            lines.append("")

        lines.extend([
            "=" * 50,
            "由 数据处理自动化 AI Agent 自动生成",
        ])
        zf.writestr("summary.txt", "\n".join(lines))

    def _markdown_to_html(self, md_text: str, timestamp: str) -> str:
        """
        简易Markdown转HTML，不依赖外部库。
        支持标题、加粗、列表、代码块等基本语法。
        """
        import re

        html_body = md_text

        # 代码块
        html_body = re.sub(
            r'```(\w*)\n(.*?)```',
            r'<pre><code class="\1">\2</code></pre>',
            html_body, flags=re.DOTALL
        )
        # 标题
        html_body = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html_body, flags=re.MULTILINE)
        html_body = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html_body, flags=re.MULTILINE)
        html_body = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html_body, flags=re.MULTILINE)
        # 加粗
        html_body = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html_body)
        # 列表项
        html_body = re.sub(r'^- (.+)$', r'<li>\1</li>', html_body, flags=re.MULTILINE)
        # 换行
        html_body = html_body.replace('\n', '<br>\n')

        return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>数据分析报告 - {timestamp}</title>
    <style>
        body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; line-height: 1.6; color: #333; }}
        h1 {{ color: #1a1a2e; border-bottom: 2px solid #e94560; padding-bottom: 10px; }}
        h2 {{ color: #16213e; }}
        h3 {{ color: #0f3460; }}
        pre {{ background: #f5f5f5; padding: 15px; border-radius: 5px; overflow-x: auto; }}
        code {{ font-family: Consolas, monospace; }}
        li {{ margin: 5px 0; }}
        strong {{ color: #e94560; }}
    </style>
</head>
<body>
{html_body}
</body>
</html>"""


# ============================================================
# 便捷函数
# ============================================================
def create_download_zip(
    df: pd.DataFrame,
    figures: Optional[List] = None,
    report: str = "",
    history: Optional[List[dict]] = None,
) -> bytes:
    """
    一键创建导出ZIP。

    Args:
        df: 数据框
        figures: 图表列表
        report: 报告文本
        history: 对话历史

    Returns:
        bytes: ZIP文件字节
    """
    exporter = DataExporter()
    return exporter.create_export_zip(df, figures, report, history)
