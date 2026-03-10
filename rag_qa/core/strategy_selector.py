"""检索策略选择模块"""
from typing import List, Dict, Any, Optional
from enum import Enum
import sys
sys.path.append('..')
from base.config import config
from base.logger import get_logger
from .prompts import MedicalPrompts

logger = get_logger(__name__)


class RetrievalStrategy(Enum):
    """检索策略枚举"""
    DIRECT = "direct"           # 直接检索
    HYDE = "hyde"               # 假设答案检索
    SUB_QUERY = "sub_query"     # 子查询检索
    BACK_QUERY = "back_query"   # 回溯问题检索


class StrategySelector:
    """检索策略选择器"""

    def __init__(self, llm_client=None):
        """
        初始化策略选择器

        Args:
            llm_client: LLM客户端
        """
        self.llm_client = llm_client

    def select_strategy(self, query: str) -> RetrievalStrategy:
        """
        选择检索策略

        Args:
            query: 用户查询

        Returns:
            检索策略
        """
        # 规则优先：根据查询特征选择策略
        strategy = self._rule_based_selection(query)

        if strategy:
            return strategy

        # 使用LLM选择
        if self.llm_client:
            return self._llm_based_selection(query)

        # 默认策略
        return RetrievalStrategy.DIRECT

    def _rule_based_selection(self, query: str) -> Optional[RetrievalStrategy]:
        """基于规则的策略选择"""

        # 检测查询复杂度
        # 多条件查询 -> 子查询
        if self._is_multi_condition_query(query):
            return RetrievalStrategy.SUB_QUERY

        # 需要 deep understanding -> HyDE
        if self._needs_hyde(query):
            return RetrievalStrategy.HYDE

        # 涉及上下文 -> 回溯查询
        if self._needs_context(query):
            return RetrievalStrategy.BACK_QUERY

        # 简单查询 -> 直接检索
        if self._is_simple_query(query):
            return RetrievalStrategy.DIRECT

        return None

    def _is_multi_condition_query(self, query: str) -> bool:
        """检测多条件查询"""
        multi_condition_patterns = [
            '和', '并且', '同时', '以及', '还有', '加上',
            '既', '又', '同时服用'
        ]
        return sum(1 for p in multi_condition_patterns if p in query) >= 1

    def _needs_hyde(self, query: str) -> bool:
        """检测是否需要HyDE"""
        hyde_patterns = [
            '为什么', '原因', '原理', '机制', '如何工作',
            '什么情况下', '什么时候', '怎样判断'
        ]
        return any(p in query for p in hyde_patterns)

    def _needs_context(self, query: str) -> bool:
        """检测是否需要上下文"""
        context_patterns = [
            '刚才', '之前', '上面', '前面', '上次',
            '还有呢', '另外呢', '接着'
        ]
        return any(p in query for p in context_patterns)

    def _is_simple_query(self, query: str) -> bool:
        """检测简单查询"""
        # 短查询且包含明确的药品名称
        if len(query) < 20:
            return True

        # 明确的用法用量问题
        simple_patterns = [
            '用法', '用量', '剂量', '怎么吃', '说明书'
        ]
        return any(p in query for p in simple_patterns)

    def _llm_based_selection(self, query: str) -> RetrievalStrategy:
        """使用LLM选择策略"""
        try:
            prompt = MedicalPrompts.get_strategy_prompt(query)
            response = self.llm_client.generate(prompt, max_tokens=10)

            strategy_name = response.strip().lower()

            if 'hyde' in strategy_name:
                return RetrievalStrategy.HYDE
            elif 'sub_query' in strategy_name:
                return RetrievalStrategy.SUB_QUERY
            elif 'back_query' in strategy_name:
                return RetrievalStrategy.BACK_QUERY
            else:
                return RetrievalStrategy.DIRECT

        except Exception as e:
            logger.error(f"LLM策略选择失败: {e}")
            return RetrievalStrategy.DIRECT

    def generate_hyde_query(self, query: str) -> str:
        """
        生成HyDE假设答案

        Args:
            query: 原始查询

        Returns:
            假设答案（用于检索）
        """
        if not self.llm_client:
            return query

        try:
            prompt = MedicalPrompts.get_hyde_prompt(query)
            hyde_answer = self.llm_client.generate(prompt, max_tokens=200)

            # 合并原始查询和假设答案
            enhanced_query = f"{query}\n{hyde_answer}"

            return enhanced_query

        except Exception as e:
            logger.error(f"HyDE生成失败: {e}")
            return query

    def generate_sub_queries(self, query: str) -> List[str]:
        """
        生成子查询

        Args:
            query: 原始查询

        Returns:
            子查询列表
        """
        if not self.llm_client:
            return [query]

        try:
            prompt = MedicalPrompts.get_sub_query_prompt(query)
            response = self.llm_client.generate(prompt, max_tokens=200)

            # 解析子查询
            sub_queries = [
                line.strip()
                for line in response.strip().split('\n')
                if line.strip() and not line.strip().startswith(('1', '2', '3', '4', '5'))
            ]

            # 确保包含原始查询
            if query not in sub_queries:
                sub_queries.append(query)

            return sub_queries[:5]  # 最多5个子查询

        except Exception as e:
            logger.error(f"子查询生成失败: {e}")
            return [query]


# 全局实例
strategy_selector = StrategySelector()