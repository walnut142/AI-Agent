# RAG 知识库模块
# 将常用数据分析代码片段存入知识库，检索相似任务的参考代码，减少 LLM 幻觉
#
# 架构：
#   1. 知识条目 = (任务描述, 参考代码, 标签)
#   2. 向量化：使用 TF-IDF 做文本向量化（轻量级，无需额外API）
#   3. 检索：余弦相似度匹配用户指令与知识库条目
#   4. 增强：将检索到的参考代码注入到 LLM prompt 中，引导生成准确代码

import os
import json
import math
import re
from typing import List, Dict, Tuple, Optional
from collections import Counter
from dataclasses import dataclass, field, asdict
import config


# ============================================================
# 数据结构：知识条目
# ============================================================
@dataclass
class KnowledgeEntry:
    """
    知识库中的单个条目。
    每个条目对应一个数据分析任务及其参考代码。
    """
    entry_id: str                       # 唯一标识
    task_description: str               # 任务描述（自然语言，用于检索）
    code_template: str                  # 参考代码模板
    tags: List[str] = field(default_factory=list)  # 标签
    category: str = ""                  # 分类: clean / transform / visualize / analyze
    usage_count: int = 0                # 被检索使用的次数（用于排序优化）


# ============================================================
# TF-IDF 向量化器（轻量实现，无需额外依赖）
# ============================================================
class SimpleTFIDFVectorizer:
    """
    简易 TF-IDF 向量化器。
    将中文/英文文本分词后计算 TF-IDF 向量，用于计算文本相似度。
    不依赖外部库，适合轻量级知识库场景。
    """

    def __init__(self):
        self.vocabulary: Dict[str, int] = {}  # 词 → 索引映射
        self.idf: Dict[str, float] = {}       # 词 → IDF值

    def _tokenize(self, text: str) -> List[str]:
        """
        简易中英文分词。
        英文按空格拆分，中文按字符拆分（bigram），同时保留关键术语。
        """
        text = text.lower().strip()
        # 提取英文单词
        en_words = re.findall(r'[a-z_][a-z0-9_]*', text)
        # 提取中文字符的 bigram
        cn_chars = re.findall(r'[一-鿿]', text)
        cn_bigrams = [cn_chars[i] + cn_chars[i + 1] for i in range(len(cn_chars) - 1)]
        # 也保留单个中文字符
        return en_words + cn_bigrams + cn_chars

    def fit(self, documents: List[str]) -> "SimpleTFIDFVectorizer":
        """
        在语料库上训练 TF-IDF。

        Args:
            documents: 文本列表

        Returns:
            self
        """
        # 构建词汇表
        all_tokens = set()
        doc_tokens = []
        for doc in documents:
            tokens = self._tokenize(doc)
            doc_tokens.append(tokens)
            all_tokens.update(tokens)

        self.vocabulary = {token: idx for idx, token in enumerate(sorted(all_tokens))}

        # 计算 IDF
        n_docs = len(documents)
        doc_freq = Counter()
        for tokens in doc_tokens:
            unique_tokens = set(tokens)
            for t in unique_tokens:
                doc_freq[t] += 1

        self.idf = {
            t: math.log((n_docs + 1) / (df + 1)) + 1
            for t, df in doc_freq.items()
        }

        return self

    def transform(self, text: str) -> List[float]:
        """
        将单条文本转换为 TF-IDF 向量。

        Args:
            text: 输入文本

        Returns:
            List[float]: TF-IDF 向量（维度=词汇表大小）
        """
        tokens = self._tokenize(text)
        token_counts = Counter(tokens)
        total = len(tokens) if tokens else 1

        vector = [0.0] * len(self.vocabulary)
        for token, count in token_counts.items():
            if token in self.vocabulary:
                tf = count / total
                idf_val = self.idf.get(token, 1.0)
                vector[self.vocabulary[token]] = tf * idf_val

        return vector


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """计算两个向量的余弦相似度。"""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ============================================================
# RAG 知识库
# ============================================================
class RAGKnowledgeBase:
    """
    RAG (Retrieval-Augmented Generation) 知识库。

    功能:
    1. 内置常用数据分析代码模板（零配置可用）
    2. 支持用户自定义添加知识条目
    3. 基于 TF-IDF 的语义检索，找到最相关的参考代码
    4. 检索结果注入 LLM prompt，提升代码生成准确率
    """

    def __init__(self, knowledge_dir: str = config.RAG_KNOWLEDGE_DIR):
        """
        初始化知识库，加载内置条目和用户自定义条目。

        Args:
            knowledge_dir: 知识库存储目录
        """
        self.knowledge_dir = knowledge_dir
        os.makedirs(knowledge_dir, exist_ok=True)

        self.entries: List[KnowledgeEntry] = []
        self.vectorizer: Optional[SimpleTFIDFVectorizer] = None
        self._vectors: List[List[float]] = []

        # 加载内置知识条目
        self._load_builtin_entries()

        # 加载用户自定义条目
        self._load_custom_entries()

        # 构建索引
        self._build_index()

    def _load_builtin_entries(self):
        """加载内置的常用数据分析代码模板。"""
        builtins = [
            # 数据清洗类
            KnowledgeEntry(
                entry_id="clean_001",
                task_description="删除所有包含空值的行",
                code_template="df = df.dropna()",
                tags=["缺失值", "删除", "dropna"],
                category="clean",
            ),
            KnowledgeEntry(
                entry_id="clean_002",
                task_description="用均值填充数值列的空值",
                code_template="""numeric_cols = df.select_dtypes(include='number').columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())""",
                tags=["缺失值", "填充", "均值", "fillna"],
                category="clean",
            ),
            KnowledgeEntry(
                entry_id="clean_003",
                task_description="用中位数填充空值，用众数填充分类空值",
                code_template="""for col in df.columns:
    if df[col].dtype in ['float64', 'int64']:
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else '未知')""",
                tags=["缺失值", "中位数", "众数", "智能填充"],
                category="clean",
            ),
            KnowledgeEntry(
                entry_id="clean_004",
                task_description="删除重复行",
                code_template="df = df.drop_duplicates()",
                tags=["重复", "去重", "drop_duplicates"],
                category="clean",
            ),
            KnowledgeEntry(
                entry_id="clean_005",
                task_description="去除字符串列的首尾空格",
                code_template="""str_cols = df.select_dtypes(include='object').columns
for col in str_cols:
    df[col] = df[col].str.strip()""",
                tags=["空格", "清理", "strip"],
                category="clean",
            ),
            KnowledgeEntry(
                entry_id="clean_006",
                task_description="将列名转为小写并用下划线替换空格",
                code_template="df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('-', '_')",
                tags=["列名", "重命名", "规范化"],
                category="clean",
            ),
            # 数据筛选类
            KnowledgeEntry(
                entry_id="filter_001",
                task_description="筛选某列大于指定值的数据",
                code_template="df = df[df['{column}'] > {value}]",
                tags=["筛选", "条件", "大于"],
                category="transform",
            ),
            KnowledgeEntry(
                entry_id="filter_002",
                task_description="筛选某列等于指定值的数据",
                code_template="df = df[df['{column}'] == '{value}']",
                tags=["筛选", "条件", "等于"],
                category="transform",
            ),
            KnowledgeEntry(
                entry_id="filter_003",
                task_description="按日期范围筛选数据",
                code_template="""df['{date_column}'] = pd.to_datetime(df['{date_column}'])
df = df[(df['{date_column}'] >= '{start_date}') & (df['{date_column}'] <= '{end_date}')]""",
                tags=["日期", "范围", "筛选", "时间"],
                category="transform",
            ),
            # 分组聚合类
            KnowledgeEntry(
                entry_id="agg_001",
                task_description="按某列分组计算平均值",
                code_template="result = df.groupby('{group_column}')['{value_column}'].mean().reset_index()",
                tags=["分组", "平均值", "groupby"],
                category="analyze",
            ),
            KnowledgeEntry(
                entry_id="agg_002",
                task_description="按多列分组计算多个聚合统计",
                code_template="""result = df.groupby('{group_column}').agg(
    avg_{value}=('{value_column}', 'mean'),
    sum_{value}=('{value_column}', 'sum'),
    count=('{value_column}', 'count')
).reset_index()""",
                tags=["分组", "聚合", "统计", "groupby", "agg"],
                category="analyze",
            ),
            KnowledgeEntry(
                entry_id="agg_003",
                task_description="按月度/季度/年度汇总时间序列数据",
                code_template="""df['{date_column}'] = pd.to_datetime(df['{date_column}'])
df.set_index('{date_column}', inplace=True)
monthly = df['{value_column}'].resample('M').agg(['mean', 'sum', 'count']).reset_index()
df.reset_index(inplace=True)""",
                tags=["时间序列", "月度", "resample", "汇总"],
                category="analyze",
            ),
            KnowledgeEntry(
                entry_id="agg_004",
                task_description="数据透视表分析",
                code_template="""pivot = pd.pivot_table(
    df,
    values='{value_column}',
    index='{row_column}',
    columns='{col_column}',
    aggfunc='sum',
    fill_value=0
)
print(pivot)""",
                tags=["透视表", "pivot_table", "交叉分析"],
                category="analyze",
            ),
            # 统计分析类
            KnowledgeEntry(
                entry_id="stat_001",
                task_description="计算相关性矩阵并绘制热力图",
                code_template="""import seaborn as sns
corr = df.select_dtypes(include='number').corr()
print(corr)
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('相关性矩阵热力图')
plt.tight_layout()
plt.show()""",
                tags=["相关性", "热力图", "corr", "seaborn"],
                category="analyze",
            ),
            KnowledgeEntry(
                entry_id="stat_002",
                task_description="计算各列的描述性统计信息",
                code_template="""desc = df.describe(include='all')
print(desc)
print("\\n各列数据类型:")
print(df.dtypes)
print("\\n各列缺失值:")
print(df.isnull().sum())""",
                tags=["统计", "describe", "描述性统计"],
                category="analyze",
            ),
            # 可视化类
            KnowledgeEntry(
                entry_id="viz_001",
                task_description="绘制柱状图",
                code_template="""plt.figure(figsize={figsize})
plt.bar(df['{x_column}'], df['{y_column}'])
plt.xlabel('{x_label}')
plt.ylabel('{y_label}')
plt.title('{title}')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()""",
                tags=["柱状图", "bar", "可视化"],
                category="visualize",
            ),
            KnowledgeEntry(
                entry_id="viz_002",
                task_description="绘制折线图",
                code_template="""plt.figure(figsize={figsize})
plt.plot(df['{x_column}'], df['{y_column}'], marker='o')
plt.xlabel('{x_label}')
plt.ylabel('{y_label}')
plt.title('{title}')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()""",
                tags=["折线图", "line", "趋势"],
                category="visualize",
            ),
            KnowledgeEntry(
                entry_id="viz_003",
                task_description="绘制饼图",
                code_template="""plt.figure(figsize=(8, 8))
counts = df['{column}'].value_counts()
plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90)
plt.title('{title}')
plt.tight_layout()
plt.show()""",
                tags=["饼图", "pie", "占比"],
                category="visualize",
            ),
            KnowledgeEntry(
                entry_id="viz_004",
                task_description="绘制散点图和分布图",
                code_template="""fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(df['{x_column}'], df['{y_column}'], alpha=0.5)
axes[0].set_xlabel('{x_label}')
axes[0].set_ylabel('{y_label}')
axes[0].set_title('散点图')
df['{value_column}'].hist(ax=axes[1], bins=30, edgecolor='black')
axes[1].set_title('{value_column} 分布')
plt.tight_layout()
plt.show()""",
                tags=["散点图", "分布", "直方图", "scatter", "hist"],
                category="visualize",
            ),
            # 数据转换类
            KnowledgeEntry(
                entry_id="trans_001",
                task_description="将字符串日期列转为datetime类型",
                code_template="df['{column}'] = pd.to_datetime(df['{column}'], errors='coerce')",
                tags=["日期", "类型转换", "to_datetime"],
                category="transform",
            ),
            KnowledgeEntry(
                entry_id="trans_002",
                task_description="创建新列（基于现有列计算）",
                code_template="df['{new_column}'] = df['{col_a}'] {operator} df['{col_b}']",
                tags=["新列", "计算", "衍生指标"],
                category="transform",
            ),
            KnowledgeEntry(
                entry_id="trans_003",
                task_description="对分类变量进行独热编码",
                code_template="df = pd.get_dummies(df, columns=['{column}'], prefix='{prefix}', drop_first=True)",
                tags=["独热编码", "one-hot", "get_dummies", "分类"],
                category="transform",
            ),
        ]
        self.entries.extend(builtins)

    def _load_custom_entries(self):
        """从磁盘加载用户自定义的知识条目。"""
        custom_file = os.path.join(self.knowledge_dir, "custom_entries.json")
        if os.path.exists(custom_file):
            try:
                with open(custom_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for item in data:
                    self.entries.append(KnowledgeEntry(**item))
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

    def save_custom_entry(self, entry: KnowledgeEntry):
        """
        保存用户自定义知识条目到磁盘。

        Args:
            entry: 知识条目
        """
        self.entries.append(entry)
        self._build_index()

        custom_file = os.path.join(self.knowledge_dir, "custom_entries.json")
        custom_entries = [
            asdict(e) for e in self.entries if e.entry_id.startswith("custom_")
        ]
        with open(custom_file, "w", encoding="utf-8") as f:
            json.dump(custom_entries, f, ensure_ascii=False, indent=2)

    def _build_index(self):
        """构建 TF-IDF 索引。"""
        if not self.entries:
            return

        documents = [e.task_description + " " + " ".join(e.tags) for e in self.entries]
        self.vectorizer = SimpleTFIDFVectorizer().fit(documents)
        self._vectors = [self.vectorizer.transform(doc) for doc in documents]

    def retrieve(
        self, query: str, top_k: int = config.RAG_TOP_K
    ) -> List[Tuple[KnowledgeEntry, float]]:
        """
        根据用户查询，检索最相关的知识条目。

        Args:
            query: 用户查询文本（自然语言指令）
            top_k: 返回的最大结果数

        Returns:
            List[Tuple[KnowledgeEntry, float]]: (条目, 相似度) 列表，按相似度降序
        """
        if not self.entries or not self.vectorizer:
            return []

        query_vec = self.vectorizer.transform(query)

        scored = []
        for i, entry_vec in enumerate(self._vectors):
            sim = cosine_similarity(query_vec, entry_vec)
            if sim >= config.RAG_SIMILARITY_THRESHOLD:
                scored.append((self.entries[i], sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def build_rag_context(self, query: str) -> str:
        """
        为 LLM 构建 RAG 增强上下文。
        将检索到的参考代码格式化为可注入 prompt 的文本。

        Args:
            query: 用户查询

        Returns:
            str: RAG上下文文本（可直接拼接到prompt中）
        """
        results = self.retrieve(query)
        if not results:
            return ""

        context_parts = ["=== 知识库参考代码（供参考，请根据实际数据列名调整）===\n"]
        for entry, score in results:
            context_parts.append(
                f"【参考】任务: {entry.task_description}\n"
                f"代码:\n```python\n{entry.code_template}\n```\n"
                f"相关度: {score:.2f}\n"
            )

        return "\n".join(context_parts)
