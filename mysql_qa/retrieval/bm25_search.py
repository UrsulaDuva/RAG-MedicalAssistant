"""BM25检索模块"""
import math
from typing import List, Dict, Any, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
import jieba
import sys
sys.path.append('..')
from base.logger import get_logger
from ..utils.preprocess import preprocess_text, load_medical_dict

logger = get_logger(__name__)


class BM25Searcher:
    """BM25检索器"""

    def __init__(self, qa_data: List[Dict[str, Any]] = None):
        """
        初始化BM25检索器

        Args:
            qa_data: 问答数据列表，每个元素包含 question, answer 等字段
        """
        self.qa_data = qa_data or []
        self.bm25 = None
        self.tokenized_corpus = []

        # 加载医疗词典
        load_medical_dict()

        if self.qa_data:
            self._build_index()

    def _build_index(self):
        """构建BM25索引"""
        questions = [qa.get('question', '') for qa in self.qa_data]
        self.tokenized_corpus = [list(jieba.cut(q)) for q in questions]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info(f"BM25索引构建完成，共 {len(self.qa_data)} 条数据")

    def add_documents(self, qa_data: List[Dict[str, Any]]):
        """添加文档并重建索引"""
        self.qa_data.extend(qa_data)
        self._build_index()

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        检索最相关的问答

        Args:
            query: 查询文本
            top_k: 返回top-k个结果

        Returns:
            检索结果列表，包含问答内容和得分
        """
        if not self.bm25:
            return []

        # 分词
        tokenized_query = list(jieba.cut(query))

        # 获取BM25得分
        scores = self.bm25.get_scores(tokenized_query)

        # 获取top-k索引
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有正分数的结果
                result = {
                    'id': self.qa_data[idx].get('id'),
                    'question': self.qa_data[idx].get('question'),
                    'answer': self.qa_data[idx].get('answer'),
                    'category': self.qa_data[idx].get('category'),
                    'bm25_score': float(scores[idx])
                }
                results.append(result)

        return results

    def search_with_threshold(self, query: str, threshold: float = 0.85,
                               top_k: int = 1) -> Tuple[List[Dict[str, Any]], float]:
        """
        带阈值的检索，返回归一化后的得分

        Args:
            query: 查询文本
            threshold: 得分阈值
            top_k: 返回结果数量

        Returns:
            (结果列表, 最高得分)
        """
        results = self.search(query, top_k)

        if not results:
            return [], 0.0

        # 计算softmax归一化得分
        scores = [r['bm25_score'] for r in results]
        max_score = self._softmax_normalize(scores)[0]

        return results, max_score

    def _softmax_normalize(self, scores: List[float]) -> List[float]:
        """使用softmax归一化得分"""
        if not scores:
            return []

        scores = np.array(scores)

        # 防止数值溢出
        scores = scores - np.max(scores)
        exp_scores = np.exp(scores)
        softmax_scores = exp_scores / np.sum(exp_scores)

        return softmax_scores.tolist()

    def get_best_match(self, query: str) -> Tuple[Dict[str, Any], float]:
        """
        获取最佳匹配

        Args:
            query: 查询文本

        Returns:
            (最佳匹配结果, 得分)
        """
        results = self.search(query, top_k=1)

        if not results:
            return None, 0.0

        # 归一化得分
        normalized_score = self._normalize_score(results[0]['bm25_score'])

        return results[0], normalized_score

    def _normalize_score(self, score: float) -> float:
        """
        将BM25原始得分归一化到0-1范围

        使用sigmoid函数进行归一化
        """
        # 调整参数使得得分分布更合理
        # score通常在0-30之间，使用调整后的sigmoid
        normalized = 1 / (1 + math.exp(-0.2 * (score - 10)))
        return normalized


class HybridBM25Searcher(BM25Searcher):
    """混合BM25检索器，结合关键词和语义信息"""

    def __init__(self, qa_data: List[Dict[str, Any]] = None):
        super().__init__(qa_data)
        self.keywords_weight = 0.3
        self.question_weight = 0.7

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """混合检索"""
        # 基础BM25检索
        base_results = super().search(query, top_k * 2)

        if not base_results:
            return []

        # 关键词匹配加分
        query_keywords = set(jieba.cut(query))

        for result in base_results:
            qa = self.qa_data[result['id'] - 1] if result['id'] else {}
            stored_keywords = qa.get('keywords', '')

            if stored_keywords:
                stored_keywords_set = set(stored_keywords.split(','))
                keyword_overlap = len(query_keywords & stored_keywords_set)

                # 关键词匹配加分
                result['bm25_score'] += keyword_overlap * 0.5

        # 重新排序
        base_results.sort(key=lambda x: x['bm25_score'], reverse=True)

        return base_results[:top_k]