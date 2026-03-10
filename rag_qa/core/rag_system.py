"""RAG系统核心模块"""
# 在任何其他导入之前设置环境变量，禁用 TensorFlow
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import json
from typing import List, Dict, Any, Optional, Generator, AsyncGenerator
import sys
sys.path.append('..')
from base.config import config
from base.logger import get_logger

from .vector_store import MilvusVectorStore, vector_store
from .document_processor import document_processor
from .query_classifier import QueryClassifier, query_classifier
from .strategy_selector import StrategySelector, strategy_selector, RetrievalStrategy
from .prompts import MedicalPrompts

logger = get_logger(__name__)


class LLMClient:
    """LLM客户端（阿里云DashScope）"""

    def __init__(self):
        self.config = config.llm
        self.model = self.config['model']
        self.api_key = self.config['dashscope_api_key']
        self.base_url = self.config['dashscope_base_url']
        self._client = None

    def _get_client(self):
        """获取OpenAI客户端"""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        return self._client

    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        history: List[Dict[str, str]] = None
    ) -> str:
        """生成回复"""
        client = self._get_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 添加对话历史
        if history:
            for msg in history:
                messages.append({
                    "role": msg.get('role', 'user'),
                    "content": msg.get('content', '')
                })

        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )

        return response.choices[0].message.content

    def generate_stream(
        self,
        prompt: str,
        system_prompt: str = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        history: List[Dict[str, str]] = None
    ) -> Generator[str, None, None]:
        """流式生成回复"""
        client = self._get_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 添加对话历史
        if history:
            for msg in history:
                messages.append({
                    "role": msg.get('role', 'user'),
                    "content": msg.get('content', '')
                })

        messages.append({"role": "user", "content": prompt})

        stream = client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def generate_stream_async(
        self,
        prompt: str,
        system_prompt: str = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        history: List[Dict[str, str]] = None
    ) -> AsyncGenerator[str, None]:
        """异步流式生成回复"""
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 添加对话历史
        if history:
            for msg in history:
                messages.append({
                    "role": msg.get('role', 'user'),
                    "content": msg.get('content', '')
                })

        messages.append({"role": "user", "content": prompt})

        stream = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True
        )

        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class EmbeddingModel:
    """向量嵌入模型（BGE-M3）"""

    def __init__(self, model_path: str = None):
        self.model_path = model_path or str(config.models_dir / 'bge-m3')
        self._model = None
        self._tokenizer = None
        self._device = None

    def _load_model(self):
        """加载模型"""
        if self._model is None:
            import time
            start = time.time()
            try:
                import torch

                # 设置设备
                self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

                # 使用 transformers 直接加载，避免 sentence-transformers 的依赖问题
                from transformers import AutoModel, AutoTokenizer

                logger.info(f"正在加载嵌入模型: {self.model_path}")
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self._model = AutoModel.from_pretrained(self.model_path, trust_remote_code=True)
                self._model.to(self._device)
                self._model.eval()

                elapsed = time.time() - start
                logger.info(f"嵌入模型加载完成: {self.model_path}, 设备: {self._device}, 耗时: {elapsed:.2f}s")
            except Exception as e:
                logger.error(f"嵌入模型加载失败: {e}")
                raise

    def encode(self, texts: List[str]) -> List[List[float]]:
        """编码文本为向量"""
        import time
        start = time.time()
        self._load_model()

        import torch

        # 分词
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        # 获取嵌入
        with torch.no_grad():
            outputs = self._model(**inputs)
            # 使用 CLS token 的嵌入作为句子嵌入
            embeddings = outputs.last_hidden_state[:, 0, :]

        # 归一化
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        elapsed = time.time() - start
        logger.debug(f"向量编码完成: {len(texts)} 条文本, 耗时: {elapsed:.2f}s")

        return embeddings.cpu().tolist()

    def encode_single(self, text: str) -> List[float]:
        """编码单个文本"""
        return self.encode([text])[0]


class Reranker:
    """重排序模型（BGE-Reranker）"""

    def __init__(self, model_path: str = None):
        self.model_path = model_path or str(config.models_dir / 'bge-reranker-large')
        self._model = None

    def _load_model(self):
        """加载模型"""
        if self._model is None:
            import time
            start = time.time()
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"正在加载重排序模型: {self.model_path}")
                self._model = CrossEncoder(self.model_path)
                elapsed = time.time() - start
                logger.info(f"重排序模型加载完成: {self.model_path}, 耗时: {elapsed:.2f}s")
            except Exception as e:
                logger.error(f"重排序模型加载失败: {e}")

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """重排序文档"""
        self._load_model()

        if not documents:
            return []

        # 构建查询-文档对
        pairs = [(query, doc['content']) for doc in documents]

        # 计算相关性得分
        scores = self._model.predict(pairs)

        # 添加得分并排序
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)

        # 按得分排序
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)

        return sorted_docs[:top_k]


class RAGSystem:
    """RAG问答系统"""

    def __init__(self):
        self.vector_store = vector_store
        self.document_processor = document_processor
        self.query_classifier = query_classifier
        self.strategy_selector = strategy_selector
        self.llm_client = LLMClient()
        self.embedding_model = EmbeddingModel()
        self.reranker = Reranker()

        # 初始化
        self._initialized = False

    def initialize(self):
        """初始化系统"""
        if self._initialized:
            return

        import time
        start = time.time()

        # 连接向量数据库
        self.vector_store.connect()
        self.vector_store.create_collection()
        self.vector_store.load_collection()

        # 预热嵌入模型
        logger.info("预热嵌入模型...")
        self.embedding_model.encode_single("预热测试")

        # 预热重排序模型
        logger.info("预热重排序模型...")
        self.reranker.rerank("测试", [{'content': '测试文档'}], top_k=1)

        elapsed = time.time() - start
        self._initialized = True
        logger.info(f"RAG系统初始化完成，总耗时: {elapsed:.2f}s")

    def query(
        self,
        question: str,
        source_filter: str = None,
        session_id: str = None,
        use_rerank: bool = True,
        history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        查询并返回答案

        Args:
            question: 用户问题
            source_filter: 来源过滤
            session_id: 会话ID
            use_rerank: 是否使用重排序
            history: 对话历史

        Returns:
            答案和相关信息
        """
        # 初始化
        self.initialize()

        # 1. 检测问候语
        greeting_response = self.query_classifier.get_greeting_response(question)
        if greeting_response:
            return {
                'answer': greeting_response,
                'source': 'greeting',
                'confidence': 1.0
            }

        # 2. 意图分类
        intent, confidence = self.query_classifier.classify(question)

        # 3. 通用健康知识 -> 直接调用LLM
        if intent == "通用健康知识" and confidence > 0.8:
            answer = self._generate_general_answer(question, history)
            return {
                'answer': answer,
                'source': 'llm',
                'intent': intent,
                'confidence': confidence
            }

        # 4. 专业咨询 -> RAG流程
        return self._rag_query(question, source_filter, use_rerank, history)

    def _rag_query(
        self,
        question: str,
        source_filter: str = None,
        use_rerank: bool = True,
        history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """RAG查询流程"""
        import time

        # 选择检索策略
        t0 = time.time()
        strategy = self.strategy_selector.select_strategy(question)
        logger.info(f"[性能] 策略选择: {time.time()-t0:.2f}s, 策略: {strategy.value}")

        # 根据策略生成增强查询
        t0 = time.time()
        enhanced_queries = self._apply_strategy(question, strategy)
        logger.info(f"[性能] 增强查询生成: {time.time()-t0:.2f}s")

        # 执行检索
        t0 = time.time()
        all_docs = []
        for query in enhanced_queries:
            docs = self._retrieve(query, source_filter)
            all_docs.extend(docs)
        logger.info(f"[性能] 向量检索: {time.time()-t0:.2f}s, 文档数: {len(all_docs)}")

        # 去重
        t0 = time.time()
        unique_docs = self._deduplicate_docs(all_docs)
        logger.info(f"[性能] 去重: {time.time()-t0:.2f}s, 唯一文档数: {len(unique_docs)}")

        # 重排序
        t0 = time.time()
        if use_rerank and unique_docs:
            unique_docs = self.reranker.rerank(question, unique_docs, top_k=5)
        logger.info(f"[性能] 重排序: {time.time()-t0:.2f}s")

        # 构建上下文
        t0 = time.time()
        context = self._build_context(unique_docs)
        logger.info(f"[性能] 构建上下文: {time.time()-t0:.2f}s")

        # 生成答案
        t0 = time.time()
        answer = self._generate_rag_answer(question, context, history)
        logger.info(f"[性能] LLM生成: {time.time()-t0:.2f}s")

        return {
            'answer': answer,
            'source': 'rag',
            'documents': unique_docs,
            'strategy': strategy.value,
            'context': context
        }

    def _apply_strategy(self, question: str, strategy: RetrievalStrategy) -> List[str]:
        """应用检索策略"""
        if strategy == RetrievalStrategy.HYDE:
            hyde_query = self.strategy_selector.generate_hyde_query(question)
            return [question, hyde_query]
        elif strategy == RetrievalStrategy.SUB_QUERY:
            sub_queries = self.strategy_selector.generate_sub_queries(question)
            return sub_queries
        else:
            return [question]

    def _retrieve(
        self,
        query: str,
        source_filter: str = None
    ) -> List[Dict[str, Any]]:
        """执行向量检索"""
        import time

        # 编码查询
        t0 = time.time()
        query_vector = self.embedding_model.encode_single(query)
        logger.info(f"[性能] 查询向量编码: {time.time()-t0:.2f}s")

        # 混合检索（简化版，仅使用稠密向量）
        t0 = time.time()
        docs = self.vector_store.dense_search(
            query_vector=query_vector,
            top_k=10,
            source_filter=source_filter
        )
        logger.info(f"[性能] Milvus检索: {time.time()-t0:.2f}s, 结果数: {len(docs)}")

        return docs

    def _deduplicate_docs(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """文档去重"""
        seen = set()
        unique = []

        for doc in docs:
            doc_id = doc.get('doc_id')
            if doc_id not in seen:
                seen.add(doc_id)
                unique.append(doc)

        return unique

    def _build_context(self, documents: List[Dict[str, Any]]) -> str:
        """构建上下文"""
        if not documents:
            return "暂无相关参考资料。"

        context_parts = []
        for i, doc in enumerate(documents[:5], 1):
            content = doc.get('content', '')
            source = doc.get('source', '')
            context_parts.append(f"[参考资料{i}]\n{content}")

        return "\n\n".join(context_parts)

    def _generate_rag_answer(self, question: str, context: str, history: List[Dict[str, str]] = None) -> str:
        """生成RAG答案"""
        prompt = MedicalPrompts.get_rag_prompt(context, question)

        answer = self.llm_client.generate(
            prompt,
            system_prompt=MedicalPrompts.SYSTEM_ROLE,
            max_tokens=512,
            history=history
        )

        # 添加安全提示
        answer += MedicalPrompts.SAFETY_DISCLAIMER

        return answer

    def _generate_general_answer(self, question: str, history: List[Dict[str, str]] = None) -> str:
        """生成通用健康知识回答"""
        answer = self.llm_client.generate(
            question,
            system_prompt=MedicalPrompts.SYSTEM_ROLE,
            max_tokens=256,
            history=history
        )

        return answer

    def query_stream(
        self,
        question: str,
        source_filter: str = None,
        history: List[Dict[str, str]] = None
    ) -> Generator[str, None, None]:
        """流式查询"""
        self.initialize()

        # 检测问候语
        greeting_response = self.query_classifier.get_greeting_response(question)
        if greeting_response:
            yield greeting_response
            return

        # 意图分类
        intent, confidence = self.query_classifier.classify(question)

        # 通用健康知识
        if intent == "通用健康知识" and confidence > 0.8:
            for token in self.llm_client.generate_stream(question, MedicalPrompts.SYSTEM_ROLE, history=history):
                yield token
            return

        # RAG流程
        strategy = self.strategy_selector.select_strategy(question)
        enhanced_queries = self._apply_strategy(question, strategy)

        all_docs = []
        for query in enhanced_queries:
            docs = self._retrieve(query, source_filter)
            all_docs.extend(docs)

        unique_docs = self._deduplicate_docs(all_docs)

        if unique_docs:
            unique_docs = self.reranker.rerank(question, unique_docs, top_k=5)

        context = self._build_context(unique_docs)
        prompt = MedicalPrompts.get_stream_prompt(context, question)

        # 流式输出
        for token in self.llm_client.generate_stream(prompt, MedicalPrompts.SYSTEM_ROLE, history=history):
            yield token

        # 输出安全提示
        yield MedicalPrompts.SAFETY_DISCLAIMER

    async def query_stream_async(
        self,
        question: str,
        source_filter: str = None,
        history: List[Dict[str, str]] = None
    ) -> AsyncGenerator[str, None]:
        """异步流式查询"""
        self.initialize()

        # 检测问候语
        greeting_response = self.query_classifier.get_greeting_response(question)
        if greeting_response:
            yield greeting_response
            return

        # 意图分类
        intent, confidence = self.query_classifier.classify(question)

        # 通用健康知识
        if intent == "通用健康知识" and confidence > 0.8:
            async for token in self.llm_client.generate_stream_async(question, MedicalPrompts.SYSTEM_ROLE, history=history):
                yield token
            return

        # RAG流程
        strategy = self.strategy_selector.select_strategy(question)
        enhanced_queries = self._apply_strategy(question, strategy)

        all_docs = []
        for query in enhanced_queries:
            docs = self._retrieve(query, source_filter)
            all_docs.extend(docs)

        unique_docs = self._deduplicate_docs(all_docs)

        if unique_docs:
            unique_docs = self.reranker.rerank(question, unique_docs, top_k=5)

        context = self._build_context(unique_docs)
        prompt = MedicalPrompts.get_stream_prompt(context, question)

        # 流式输出
        async for token in self.llm_client.generate_stream_async(prompt, MedicalPrompts.SYSTEM_ROLE, history=history):
            yield token

        # 输出安全提示
        yield MedicalPrompts.SAFETY_DISCLAIMER

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        source: str = "medicine"
    ) -> int:
        """添加文档到知识库"""
        self.initialize()

        # 处理文档
        chunks = []
        for doc in documents:
            doc_chunks = self.document_processor.process_document(
                content=doc.get('content', ''),
                source=doc.get('source', source),
                doc_id=doc.get('doc_id'),
                metadata=doc.get('metadata')
            )
            chunks.extend(doc_chunks)

        # 生成向量
        contents = [chunk['content'] for chunk in chunks]
        vectors = self.embedding_model.encode(contents)

        # 生成稀疏向量（简化版，使用BM25）
        sparse_vectors = self._generate_sparse_vectors(contents)

        # 插入向量库
        count = self.vector_store.insert_documents(chunks, vectors, sparse_vectors)

        return count

    def _generate_sparse_vectors(self, texts: List[str]) -> List[Dict[int, float]]:
        """生成稀疏向量"""
        import jieba
        from collections import Counter

        sparse_vectors = []

        for text in texts:
            tokens = list(jieba.cut(text))
            token_counts = Counter(tokens)

            # 转换为稀疏向量格式
            sparse_vec = {}
            for token, count in token_counts.items():
                # 使用token的hash作为索引
                idx = hash(token) % 100000
                sparse_vec[idx] = float(count)

            sparse_vectors.append(sparse_vec)

        return sparse_vectors

    def delete_documents(self, doc_id: str) -> int:
        """删除文档"""
        self.initialize()
        return self.vector_store.delete_by_doc_id(doc_id)


# 全局RAG系统实例
rag_system = RAGSystem()