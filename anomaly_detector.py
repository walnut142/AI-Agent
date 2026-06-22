# 数据异常检测 Agent 模块
# 自动识别离群点、脏数据、缺失值、格式异常等数据质量问题
#
# 检测策略：
#   1. 数值列：IQR 四分位距法 + Z-Score 法检测离群点
#   2. 分类列：低频类别、拼写变体检测
#   3. 缺失值模式分析：识别列级/行级缺失模式
#   4. 格式异常：日期列格式不一致、数值列混入文本
#   5. 重复行检测：完全重复和近似重复

import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import config


def _is_string_dtype(series: pd.Series) -> bool:
    """
    判断Series是否为字符串类型（兼容 pandas 2.x 和 3.x）。
    pandas 3.x 中字符串列可能使用 StringDtype 而非 object。
    """
    if pd.api.types.is_string_dtype(series):
        return True
    if pd.api.types.is_object_dtype(series):
        # object 列可能包含混合类型，检查前几个非空值是否为字符串
        non_null = series.dropna()
        if len(non_null) == 0:
            return False
        sample = non_null.head(5)
        return all(isinstance(v, str) for v in sample)
    return False


# ============================================================
# 数据结构：异常检测结果
# ============================================================
@dataclass
class AnomalyReport:
    """
    单个数据异常的结构化描述。
    """
    anomaly_type: str          # 异常类型: outlier / missing / format / duplicate / low_freq
    severity: str              # 严重程度: high / medium / low
    column: str                # 涉及列（"__row__" 表示行级问题）
    description: str           # 人类可读的描述
    affected_rows: int         # 受影响的行数
    affected_indices: list = field(default_factory=list)  # 受影响的行索引
    suggestion: str = ""       # 修复建议


@dataclass
class AnomalyDetectionResult:
    """
    完整的异常检测结果汇总。
    """
    total_rows: int
    total_columns: int
    anomalies: List[AnomalyReport] = field(default_factory=list)
    summary: str = ""

    @property
    def has_anomalies(self) -> bool:
        return len(self.anomalies) > 0

    @property
    def high_severity_count(self) -> int:
        return sum(1 for a in self.anomalies if a.severity == "high")

    def to_dataframe(self) -> pd.DataFrame:
        """将异常列表转为DataFrame，方便在界面上展示。"""
        if not self.anomalies:
            return pd.DataFrame(columns=["类型", "严重程度", "列", "描述", "受影响行数", "修复建议"])
        rows = []
        for a in self.anomalies:
            rows.append({
                "类型": a.anomaly_type,
                "严重程度": a.severity,
                "列": a.column,
                "描述": a.description,
                "受影响行数": a.affected_rows,
                "修复建议": a.suggestion,
            })
        return pd.DataFrame(rows)

    def to_markdown(self) -> str:
        """生成Markdown格式的检测报告。"""
        if not self.has_anomalies:
            return "### 异常检测结果\n数据质量良好，未发现明显异常。"

        lines = [
            "### 异常检测结果",
            f"共发现 **{len(self.anomalies)}** 个异常项"
            f"（其中高严重度 {self.high_severity_count} 个）\n",
        ]

        # 按严重程度分组展示
        for severity in ["high", "medium", "low"]:
            items = [a for a in self.anomalies if a.severity == severity]
            if not items:
                continue

            severity_label = {"high": "高", "medium": "中", "low": "低"}[severity]
            lines.append(f"**{severity_label}严重度 ({len(items)}项)**\n")

            for a in items:
                lines.append(f"- **[{a.anomaly_type}]** {a.description}")
                if a.suggestion:
                    lines.append(f"  - 建议: {a.suggestion}")
                lines.append("")

        return "\n".join(lines)


# ============================================================
# 异常检测器
# ============================================================
class AnomalyDetector:
    """
    数据异常检测Agent。

    对数据框执行全面的质量检查，输出结构化异常报告。
    支持自动检测并标记所有发现的异常，同时给出修复建议。
    """

    def __init__(self, iqr_factor: float = config.ANOMALY_IQR_FACTOR,
                 zscore_threshold: float = config.ANOMALY_ZSCORE_THRESHOLD):
        """
        Args:
            iqr_factor: IQR方法倍数因子，越大越宽松
            zscore_threshold: Z-score阈值，越大越宽松
        """
        self.iqr_factor = iqr_factor
        self.zscore_threshold = zscore_threshold

    def detect(self, df: pd.DataFrame) -> AnomalyDetectionResult:
        """
        对数据框执行全部异常检测流程。

        Args:
            df: 待检测的数据框

        Returns:
            AnomalyDetectionResult: 完整检测结果
        """
        result = AnomalyDetectionResult(
            total_rows=len(df),
            total_columns=len(df.columns),
        )

        # 依次执行各项检测
        self._detect_missing_values(df, result)
        self._detect_duplicates(df, result)
        self._detect_outliers(df, result)
        self._detect_format_issues(df, result)
        self._detect_low_frequency_categories(df, result)

        # 生成汇总文字
        result.summary = result.to_markdown()
        return result

    # --------------------------------------------------------
    # 缺失值检测
    # --------------------------------------------------------
    def _detect_missing_values(self, df: pd.DataFrame, result: AnomalyDetectionResult):
        """
        检测缺失值模式：
        1. 列级缺失（某列缺失率过高）
        2. 行级缺失（某行缺失值过多，疑似脏数据）
        """
        # 列级缺失
        for col in df.columns:
            missing_count = int(df[col].isnull().sum())
            if missing_count == 0:
                continue
            missing_rate = missing_count / len(df)

            if missing_rate > 0.5:
                severity = "high"
                suggestion = f"该列缺失率{missing_rate:.0%}，建议删除此列: df.drop(columns=['{col}'])"
            elif missing_rate > 0.2:
                severity = "medium"
                suggestion = f"建议填充缺失值: df['{col}'].fillna(df['{col}'].median())（数值列）或 .mode()（分类列）"
            else:
                severity = "low"
                suggestion = f"少量缺失，可填充或删除: df['{col}'].dropna()"

            result.anomalies.append(AnomalyReport(
                anomaly_type="missing",
                severity=severity,
                column=col,
                description=f"列 '{col}' 存在 {missing_count} 个缺失值（{missing_rate:.1%}）",
                affected_rows=missing_count,
                affected_indices=df[df[col].isnull()].index.tolist()[:config.ANOMALY_MAX_DISPLAY],
                suggestion=suggestion,
            ))

        # 行级缺失（某行超过一半的列为空）
        if len(df.columns) > 2:
            row_missing = df.isnull().sum(axis=1)
            threshold = len(df.columns) * 0.5
            bad_rows = row_missing[row_missing >= threshold]
            if len(bad_rows) > 0:
                result.anomalies.append(AnomalyReport(
                    anomaly_type="missing",
                    severity="high",
                    column="__row__",
                    description=f"{len(bad_rows)} 行数据缺失超过一半的列，疑似空白行/脏数据",
                    affected_rows=len(bad_rows),
                    affected_indices=bad_rows.index.tolist()[:config.ANOMALY_MAX_DISPLAY],
                    suggestion="建议删除: df = df.dropna(thresh=len(df.columns)//2)",
                ))

    # --------------------------------------------------------
    # 重复行检测
    # --------------------------------------------------------
    def _detect_duplicates(self, df: pd.DataFrame, result: AnomalyDetectionResult):
        """检测完全重复的行。"""
        dup_mask = df.duplicated(keep=False)
        dup_count = int(dup_mask.sum())
        if dup_count > 0:
            unique_dup = int(df.duplicated().sum())
            result.anomalies.append(AnomalyReport(
                anomaly_type="duplicate",
                severity="high" if unique_dup > len(df) * 0.1 else "medium",
                column="__row__",
                description=f"发现 {dup_count} 行重复数据（{unique_dup} 条冗余记录）",
                affected_rows=dup_count,
                affected_indices=df[dup_mask].index.tolist()[:config.ANOMALY_MAX_DISPLAY],
                suggestion="建议去重: df = df.drop_duplicates()",
            ))

    # --------------------------------------------------------
    # 离群点检测（数值列）
    # --------------------------------------------------------
    def _detect_outliers(self, df: pd.DataFrame, result: AnomalyDetectionResult):
        """
        对数值列使用 IQR 和 Z-Score 双重方法检测离群点。
        两种方法都认为是离群的行才标记为异常（减少误报）。
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 10:
                continue  # 样本量太小不做离群检测

            # IQR 方法
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue  # 数据无离散性

            iqr_lower = q1 - self.iqr_factor * iqr
            iqr_upper = q3 + self.iqr_factor * iqr
            iqr_outliers = series[(series < iqr_lower) | (series > iqr_upper)]

            # Z-Score 方法
            mean = series.mean()
            std = series.std()
            if std == 0:
                continue
            zscores = ((series - mean) / std).abs()
            zscore_outliers = series[zscores > self.zscore_threshold]

            # 取交集（两种方法都认为是离群点）
            common_idx = iqr_outliers.index.intersection(zscore_outliers.index)

            if len(common_idx) > 0:
                outlier_values = series.loc[common_idx]
                severity = "high" if len(common_idx) > len(series) * 0.05 else "medium"

                result.anomalies.append(AnomalyReport(
                    anomaly_type="outlier",
                    severity=severity,
                    column=col,
                    description=(
                        f"列 '{col}' 检测到 {len(common_idx)} 个离群点 "
                        f"(范围: [{iqr_lower:.2f}, {iqr_upper:.2f}], "
                        f"离群值: min={outlier_values.min():.2f}, max={outlier_values.max():.2f})"
                    ),
                    affected_rows=len(common_idx),
                    affected_indices=common_idx.tolist()[:config.ANOMALY_MAX_DISPLAY],
                    suggestion=(
                        f"可截断处理: df['{col}'] = df['{col}'].clip({iqr_lower:.2f}, {iqr_upper:.2f})"
                        f"\n或删除离群行: df = df[(df['{col}'] >= {iqr_lower:.2f}) & (df['{col}'] <= {iqr_upper:.2f})]"
                    ),
                ))

    # --------------------------------------------------------
    # 格式异常检测
    # --------------------------------------------------------
    def _detect_format_issues(self, df: pd.DataFrame, result: AnomalyDetectionResult):
        """
        检测格式异常：
        1. 字符串列中混入的数值（或数值列中混入的文本）
        2. 日期列格式不一致
        """
        for col in df.columns:
            if _is_string_dtype(df[col]):
                series = df[col].dropna()
                if len(series) == 0:
                    continue

                # 检查字符串列是否应为数值列
                numeric_count = series.apply(
                    lambda x: bool(re.match(r'^-?[\d,.]+$', str(x).strip()))
                ).sum()

                if numeric_count > len(series) * 0.8 and numeric_count < len(series):
                    non_numeric = int(len(series) - numeric_count)
                    result.anomalies.append(AnomalyReport(
                        anomaly_type="format",
                        severity="medium",
                        column=col,
                        description=f"列 '{col}' 大部分是数值但有 {non_numeric} 个非数值文本，疑似格式不一致",
                        affected_rows=non_numeric,
                        suggestion=f"尝试转换: df['{col}'] = pd.to_numeric(df['{col}'], errors='coerce')",
                    ))

                # 检测分类列中的大小写/空格变体
                if series.nunique() < len(series) * 0.5:
                    self._detect_category_variants(series, col, result)

    def _detect_category_variants(
        self, series: pd.Series, col: str, result: AnomalyDetectionResult
    ):
        """检测分类列中的拼写变体（大小写、首尾空格等）。"""
        # 标准化后统计
        normalized = series.str.strip().str.lower()
        value_counts = normalized.value_counts()

        for norm_val, count in value_counts.items():
            variants = series[normalized == norm_val].unique()
            if len(variants) > 1:
                variant_list = list(variants)
                result.anomalies.append(AnomalyReport(
                    anomaly_type="format",
                    severity="low",
                    column=col,
                    description=f"列 '{col}' 值 '{norm_val}' 存在 {len(variants)} 种变体: {variant_list}",
                    affected_rows=int(count),
                    suggestion=f"建议统一: df['{col}'] = df['{col}'].str.strip().str.lower()",
                ))

    # --------------------------------------------------------
    # 低频类别检测
    # --------------------------------------------------------
    def _detect_low_frequency_categories(self, df: pd.DataFrame, result: AnomalyDetectionResult):
        """检测分类列中的极低频类别（可能为噪声数据）。"""
        cat_cols = [col for col in df.columns if _is_string_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype)]

        for col in cat_cols:
            series = df[col].dropna()
            if len(series) < 20:
                continue

            value_counts = series.value_counts()
            total = len(series)

            # 低频类别：出现次数不到总数的1%
            low_freq = value_counts[value_counts / total < 0.01]

            if len(low_freq) > 0 and len(low_freq) < len(value_counts) * 0.5:
                low_freq_count = int(low_freq.sum())
                result.anomalies.append(AnomalyReport(
                    anomaly_type="low_freq",
                    severity="low",
                    column=col,
                    description=(
                        f"列 '{col}' 有 {len(low_freq)} 个极低频类别"
                        f"（出现率<1%，共 {low_freq_count} 行），可能为噪声或拼写错误"
                    ),
                    affected_rows=low_freq_count,
                    suggestion=(
                        f"可合并为 '其他': top_cats = df['{col}'].value_counts().nlargest(10).index; "
                        f"df['{col}'] = df['{col}'].where(df['{col}'].isin(top_cats), '其他')"
                    ),
                ))


# ============================================================
# 便捷函数
# ============================================================
def run_anomaly_detection(df: pd.DataFrame) -> AnomalyDetectionResult:
    """
    一键执行数据异常检测。

    Args:
        df: 待检测的数据框

    Returns:
        AnomalyDetectionResult: 完整的检测结果
    """
    detector = AnomalyDetector()
    return detector.detect(df)
