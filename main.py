"""
医疗用药智能问答系统 - 主逻辑模块
"""
import json
import uuid
from typing import Dict, Any, List, Optional, Generator, AsyncGenerator
import sys
sys.path.append('..')
from base.config import config
from base.logger import get_logger
from rag_qa.core import RAGSystem, rag_system
from mysql_qa import MySQLClient, RedisClient, BM25Searcher
from mysql_qa.db.mysql_client import mysql_client
from mysql_qa.cache.redis_client import redis_client
from mysql_qa.retrieval.bm25_search import BM25Searcher

logger = get_logger(__name__)


class MedicalQASystem:
    """医疗用药智能问答系统"""

    def __init__(self):
        self.rag_system = rag_system
        self.mysql_client = mysql_client
        self.redis_client = redis_client
        self.bm25_searcher = None

        self._initialized = False

    def initialize(self):
        """初始化系统"""
        if self._initialized:
            return

        # 初始化MySQL
        try:
            self.mysql_client.connect()
            self.mysql_client.create_tables()
        except Exception as e:
            logger.warning(f"MySQL初始化失败: {e}")

        # 初始化Redis
        try:
            self.redis_client.connect()
        except Exception as e:
            logger.warning(f"Redis初始化失败: {e}")

        # 初始化BM25检索器
        try:
            qa_data = self.mysql_client.get_all_qa()
            self.bm25_searcher = BM25Searcher(qa_data)
        except Exception as e:
            logger.warning(f"BM25初始化失败: {e}")
            self.bm25_searcher = BM25Searcher()

        # 初始化RAG系统
        try:
            self.rag_system.initialize()
        except Exception as e:
            logger.warning(f"RAG系统初始化失败: {e}")

        self._initialized = True
        logger.info("医疗问答系统初始化完成")

    def create_session(self) -> str:
        """创建新会话"""
        session_id = str(uuid.uuid4())
        # 会话ID直接返回，历史记录存储在MySQL中
        logger.info(f"创建会话: {session_id}")
        return session_id

    def query(
        self,
        question: str,
        session_id: str = None,
        source_filter: str = None
    ) -> Dict[str, Any]:
        """
        查询入口

        Args:
            question: 用户问题
            session_id: 会话ID
            source_filter: 来源过滤

        Returns:
            查询结果
        """
        self.initialize()

        # 获取对话历史
        history = self.get_history(session_id) if session_id else []

        # 1. 检测问候语
        from rag_qa.core.query_classifier import query_classifier
        greeting_response = query_classifier.get_greeting_response(question)
        if greeting_response:
            self._save_history(session_id, question, greeting_response)
            return self._format_response(greeting_response, 'greeting')

        # 2. 尝试BM25精确检索
        if self.bm25_searcher and self.bm25_searcher.qa_data:
            result, score = self.bm25_searcher.get_best_match(question)

            if score >= 0.85:
                answer = result.get('answer', '')
                self._save_history(session_id, question, answer)
                return self._format_response(
                    answer,
                    'bm25',
                    score=score,
                    qa_id=result.get('id')
                )

        # 3. RAG检索（传递对话历史）
        try:
            rag_result = self.rag_system.query(
                question,
                source_filter,
                session_id=session_id,
                history=history
            )
            answer = rag_result.get('answer', '')

            self._save_history(session_id, question, answer)

            return self._format_response(
                answer,
                'rag',
                documents=rag_result.get('documents'),
                strategy=rag_result.get('strategy'),
                intent=rag_result.get('intent')
            )

        except Exception as e:
            logger.error(f"RAG查询失败: {e}")
            return self._format_response(
                "抱歉，系统暂时无法回答您的问题，请稍后再试或联系客服。",
                'error'
            )

    def query_stream(
        self,
        question: str,
        session_id: str = None,
        source_filter: str = None
    ) -> Generator[str, None, None]:
        """流式查询"""
        self.initialize()

        # 获取对话历史
        history = self.get_history(session_id) if session_id else []

        # 检测问候语
        from rag_qa.core.query_classifier import query_classifier
        greeting_response = query_classifier.get_greeting_response(question)
        if greeting_response:
            self._save_history(session_id, question, greeting_response)
            yield json.dumps({
                'type': 'token',
                'token': greeting_response
            }, ensure_ascii=False)
            yield json.dumps({'type': 'end'})
            return

        # 尝试BM25精确检索
        if self.bm25_searcher and self.bm25_searcher.qa_data:
            result, score = self.bm25_searcher.get_best_match(question)

            if score >= 0.85:
                answer = result.get('answer', '')
                self._save_history(session_id, question, answer)
                yield json.dumps({
                    'type': 'token',
                    'token': answer
                }, ensure_ascii=False)
                yield json.dumps({'type': 'end'})
                return

        # RAG流式检索（传递对话历史）
        full_answer = ''
        try:
            for token in self.rag_system.query_stream(question, source_filter, history=history):
                full_answer += token
                yield json.dumps({
                    'type': 'token',
                    'token': token
                }, ensure_ascii=False)

            # 保存历史
            self._save_history(session_id, question, full_answer)

            yield json.dumps({'type': 'end'})

        except Exception as e:
            logger.error(f"流式查询失败: {e}")
            yield json.dumps({
                'type': 'error',
                'message': str(e)
            }, ensure_ascii=False)

    async def query_stream_async(
        self,
        question: str,
        session_id: str = None,
        source_filter: str = None
    ) -> AsyncGenerator[str, None]:
        """异步流式查询"""
        self.initialize()

        # 获取对话历史
        history = self.get_history(session_id) if session_id else []

        # 检测问候语
        from rag_qa.core.query_classifier import query_classifier
        greeting_response = query_classifier.get_greeting_response(question)
        if greeting_response:
            self._save_history(session_id, question, greeting_response)
            yield json.dumps({
                'type': 'token',
                'token': greeting_response
            }, ensure_ascii=False)
            yield json.dumps({'type': 'end'})
            return

        # 尝试BM25精确检索
        if self.bm25_searcher and self.bm25_searcher.qa_data:
            result, score = self.bm25_searcher.get_best_match(question)

            if score >= 0.85:
                answer = result.get('answer', '')
                self._save_history(session_id, question, answer)
                yield json.dumps({
                    'type': 'token',
                    'token': answer
                }, ensure_ascii=False)
                yield json.dumps({'type': 'end'})
                return

        # RAG流式检索（传递对话历史）
        full_answer = ''
        try:
            async for token in self.rag_system.query_stream_async(question, source_filter, history=history):
                full_answer += token
                yield json.dumps({
                    'type': 'token',
                    'token': token
                }, ensure_ascii=False)

            # 保存历史
            self._save_history(session_id, question, full_answer)

            yield json.dumps({'type': 'end'})

        except Exception as e:
            logger.error(f"异步流式查询失败: {e}")
            yield json.dumps({
                'type': 'error',
                'message': str(e)
            }, ensure_ascii=False)

    def _format_response(
        self,
        answer: str,
        source: str,
        score: float = None,
        qa_id: int = None,
        documents: List[Dict] = None,
        strategy: str = None,
        intent: str = None
    ) -> Dict[str, Any]:
        """格式化响应"""
        response = {
            'answer': answer,
            'source': source
        }

        if score is not None:
            response['score'] = score
        if qa_id is not None:
            response['qa_id'] = qa_id
        if documents:
            response['documents'] = documents
        if strategy:
            response['strategy'] = strategy
        if intent:
            response['intent'] = intent

        return response

    def _save_history(self, session_id: str, question: str, answer: str):
        """保存对话历史到MySQL"""
        if not session_id:
            return

        try:
            # 保存用户问题
            self.mysql_client.append_to_history(session_id, 'user', question)
            # 保存助手回答
            self.mysql_client.append_to_history(session_id, 'assistant', answer)
            logger.debug(f"保存历史成功: session={session_id}")
        except Exception as e:
            logger.warning(f"保存历史失败: {e}")

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        """从MySQL获取对话历史"""
        if not session_id:
            return []

        try:
            history = self.mysql_client.get_history(session_id)
            # 转换为统一格式
            return [{'role': h['role'], 'content': h['content']} for h in history]
        except Exception as e:
            logger.warning(f"获取历史失败: {e}")
            return []

    def clear_history(self, session_id: str) -> bool:
        """从MySQL清除对话历史"""
        if not session_id:
            return False

        try:
            return self.mysql_client.clear_history(session_id)
        except Exception as e:
            logger.warning(f"清除历史失败: {e}")
            return False

    def get_sources(self) -> List[str]:
        """获取有效的来源列表"""
        return config.app['valid_sources']

    def add_qa_pair(
        self,
        question: str,
        answer: str,
        category: str = 'general',
        keywords: str = None
    ) -> int:
        """添加问答对到MySQL"""
        try:
            qa_id = self.mysql_client.insert_qa(
                question=question,
                answer=answer,
                category=category,
                keywords=keywords
            )

            # 重建BM25索引
            qa_data = self.mysql_client.get_all_qa()
            self.bm25_searcher = BM25Searcher(qa_data)

            return qa_id

        except Exception as e:
            logger.error(f"添加问答对失败: {e}")
            raise

    def upload_document(
        self,
        content: str,
        source: str = 'medicine',
        metadata: Dict[str, Any] = None,
        pre_chunks: List[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """上传文档

        Args:
            content: 文档内容（如果提供了pre_chunks则忽略）
            source: 来源标识
            metadata: 元数据
            pre_chunks: 预处理好的切块（可选，用于PDF等需要特殊处理的文件）

        Returns:
            包含成功状态和切块数量的字典
        """
        try:
            if pre_chunks:
                # 使用预处理好的切块
                chunks = pre_chunks
                count = len(chunks)
            else:
                # 处理文档
                chunks = self.rag_system.document_processor.process_document(
                    content=content,
                    source=source,
                    metadata=metadata or {}
                )
                count = len(chunks)

            if not chunks:
                return {
                    'success': False,
                    'error': '文档处理后无有效切块',
                    'chunk_count': 0
                }

            # 生成向量
            contents = [chunk['content'] for chunk in chunks]
            vectors = self.rag_system.embedding_model.encode(contents)

            # 生成稀疏向量
            sparse_vectors = self.rag_system._generate_sparse_vectors(contents)

            # 确保向量库已初始化
            self.rag_system.initialize()

            # 插入向量库
            insert_count = self.rag_system.vector_store.insert_documents(chunks, vectors, sparse_vectors)

            logger.info(f"文档上传成功，切块数: {insert_count}")

            return {
                'success': True,
                'chunk_count': insert_count
            }

        except Exception as e:
            logger.error(f"上传文档失败: {e}", exc_info=True)
            return {
                'success': False,
                'error': str(e),
                'chunk_count': 0
            }

    def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        try:
            count = self.rag_system.delete_documents(doc_id)
            return count > 0
        except Exception as e:
            logger.error(f"删除文档失败: {e}")
            return False


# 全局系统实例
qa_system = MedicalQASystem()