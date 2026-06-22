# tests/test_rag_knowledge.py - RAG知识库单元测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from rag_knowledge import RAGKnowledgeBase, SimpleTFIDFVectorizer, KnowledgeEntry


class TestSimpleTFIDFVectorizer:
    """TF-IDF向量化器测试。"""

    def test_fit_transform(self):
        docs = ["删除空值数据", "填充缺失值", "绘制柱状图"]
        vec = SimpleTFIDFVectorizer().fit(docs)
        v = vec.transform("删除空值")
        assert len(v) > 0
        assert any(x > 0 for x in v)

    def test_similarity_high_for_related(self):
        docs = ["删除空值数据", "绘制柱状图"]
        vec = SimpleTFIDFVectorizer().fit(docs)
        v1 = vec.transform("剔除空值")
        v2 = vec.transform("删除缺失数据")
        # 两个相似查询的向量应该相近
        dot = sum(a * b for a, b in zip(v1, v2))
        assert dot > 0


class TestRAGKnowledgeBase:
    """RAG知识库测试。"""

    def test_builtin_entries_loaded(self):
        kb = RAGKnowledgeBase()
        assert len(kb.entries) >= 15  # 内置至少15条

    def test_retrieve_returns_results(self):
        kb = RAGKnowledgeBase()
        results = kb.retrieve("删除空值")
        assert len(results) > 0
        # 第一个结果应该相关
        assert any("空值" in e.task_description or "缺失" in e.task_description
                    for e, _ in results)

    def test_retrieve_heatmap(self):
        kb = RAGKnowledgeBase()
        results = kb.retrieve("绘制相关性热力图")
        assert len(results) > 0
        top_entry = results[0][0]
        assert "相关" in top_entry.task_description or "热力图" in top_entry.task_description

    def test_build_rag_context(self):
        kb = RAGKnowledgeBase()
        context = kb.build_rag_context("计算分组平均值")
        assert "参考代码" in context or "参考" in context
        assert "groupby" in context or "mean" in context

    def test_custom_entry_addition(self, tmp_path):
        # 使用临时目录，不影响真实知识库
        kb = RAGKnowledgeBase(knowledge_dir=str(tmp_path))
        initial_count = len(kb.entries)

        entry = KnowledgeEntry(
            entry_id="custom_test_001",
            task_description="测试自定义条目",
            code_template="print('hello')",
            tags=["测试"],
            category="custom",
        )
        kb.save_custom_entry(entry)
        assert len(kb.entries) == initial_count + 1

        # 重新加载后依然存在
        kb2 = RAGKnowledgeBase(knowledge_dir=str(tmp_path))
        custom = [e for e in kb2.entries if e.entry_id == "custom_test_001"]
        assert len(custom) == 1

    def test_irrelevant_query_returns_few(self):
        kb = RAGKnowledgeBase()
        results = kb.retrieve("量子力学薛定谔方程")
        # 不相关查询应返回很少或0条
        assert len(results) <= 1
