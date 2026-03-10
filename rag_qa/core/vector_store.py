"""Milvus向量存储模块"""
from typing import List, Dict, Any, Optional, Tuple
from pymilvus import (
    connections, Collection, FieldSchema, CollectionSchema, DataType,
    utility
)
import numpy as np
import sys
sys.path.append('..')
from base.config import config
from base.logger import get_logger

logger = get_logger(__name__)


class MilvusVectorStore:
    """Milvus向量存储"""

    def __init__(self):
        self.config = config.milvus
        self.collection = None
        self._connected = False

    def connect(self):
        """连接到Milvus"""
        if self._connected:
            return

        try:
            connections.connect(
                alias="default",
                host=self.config['host'],
                port=self.config['port']
            )
            self._connected = True
            logger.info(f"已连接到Milvus: {self.config['host']}:{self.config['port']}")
        except Exception as e:
            logger.error(f"Milvus连接失败: {e}")
            raise

    def disconnect(self):
        """断开Milvus连接"""
        if self._connected:
            connections.disconnect("default")
            self._connected = False
            logger.info("已断开Milvus连接")

    def create_collection(self, collection_name: str = None, drop_if_exists: bool = False):
        """
        创建集合

        Args:
            collection_name: 集合名称
            drop_if_exists: 如果存在是否删除
        """
        collection_name = collection_name or self.config['collection_name']

        if drop_if_exists and utility.has_collection(collection_name):
            utility.drop_collection(collection_name)
            logger.info(f"已删除旧集合: {collection_name}")

        if utility.has_collection(collection_name):
            self.collection = Collection(collection_name)
            logger.info(f"集合已存在: {collection_name}")
            return

        # 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=6000),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=1024),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="medicine_type", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="manufacturer", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="metadata", dtype=DataType.JSON),
        ]

        schema = CollectionSchema(
            fields=fields,
            description="医疗文档向量存储"
        )

        self.collection = Collection(
            name=collection_name,
            schema=schema
        )

        # 创建索引
        self._create_indexes()

        logger.info(f"集合创建完成: {collection_name}")

    def _create_indexes(self):
        """创建向量索引"""
        # 稠密向量索引
        dense_index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        self.collection.create_index(
            field_name="dense_vector",
            index_params=dense_index_params
        )

        # 稀疏向量索引
        sparse_index_params = {
            "metric_type": "IP",
            "index_type": "SPARSE_INVERTED_INDEX",
            "params": {"drop_ratio_build": 0.2}
        }
        self.collection.create_index(
            field_name="sparse_vector",
            index_params=sparse_index_params
        )

        logger.info("向量索引创建完成")

    def load_collection(self, collection_name: str = None):
        """加载集合到内存"""
        collection_name = collection_name or self.config['collection_name']

        if self.collection is None:
            self.collection = Collection(collection_name)

        self.collection.load()
        logger.info(f"集合已加载: {collection_name}")

    def release_collection(self):
        """释放集合"""
        if self.collection:
            self.collection.release()
            logger.info("集合已释放")

    def insert_documents(
        self,
        documents: List[Dict[str, Any]],
        dense_vectors: List[List[float]],
        sparse_vectors: List[Dict[int, float]]
    ) -> int:
        """
        插入文档

        Args:
            documents: 文档列表
            dense_vectors: 稠密向量列表
            sparse_vectors: 稀疏向量列表

        Returns:
            插入的文档数量
        """
        if not self.collection:
            raise ValueError("集合未初始化")

        # 准备数据 - 确保 metadata 正确编码
        import json
        metadata_list = []
        for doc in documents:
            meta = doc.get('metadata', {})
            # 确保 filename 使用正确的编码
            if isinstance(meta, dict):
                # 转换为 JSON 字符串再解析，确保编码正确
                meta = json.loads(json.dumps(meta, ensure_ascii=False))
            metadata_list.append(meta)

        data = [
            [doc.get('doc_id', str(i)) for i, doc in enumerate(documents)],
            [doc.get('parent_id', '') for doc in documents],
            [doc.get('content', '')[:6000] for doc in documents],
            dense_vectors,
            sparse_vectors,
            [doc.get('source', 'medicine') for doc in documents],
            [doc.get('medicine_type', '') for doc in documents],
            [doc.get('manufacturer', '') for doc in documents],
            metadata_list,
        ]

        result = self.collection.insert(data)
        self.collection.flush()

        logger.info(f"插入 {len(documents)} 个文档")
        return len(documents)

    def hybrid_search(
        self,
        query_dense_vector: List[float],
        query_sparse_vector: Dict[int, float],
        top_k: int = 5,
        source_filter: str = None,
        rerank: bool = True
    ) -> List[Dict[str, Any]]:
        """
        混合检索

        Args:
            query_dense_vector: 查询稠密向量
            query_sparse_vector: 查询稀疏向量
            top_k: 返回结果数
            source_filter: 来源过滤
            rerank: 是否重排序

        Returns:
            检索结果列表
        """
        from pymilvus import AnnSearchRequest, RRFReranker, WeightedRanker

        # 构建稠密向量搜索请求
        dense_search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 16}
        }
        dense_request = AnnSearchRequest(
            data=[query_dense_vector],
            anns_field="dense_vector",
            param=dense_search_params,
            limit=top_k * 2
        )

        # 构建稀疏向量搜索请求
        sparse_search_params = {
            "metric_type": "IP",
            "params": {"drop_ratio_search": 0.2}
        }
        sparse_request = AnnSearchRequest(
            data=[query_sparse_vector],
            anns_field="sparse_vector",
            param=sparse_search_params,
            limit=top_k * 2
        )

        # 构建过滤条件
        expr = None
        if source_filter:
            expr = f'source == "{source_filter}"'

        # 加权融合
        reranker = WeightedRanker(0.7, 0.3)  # 稠密向量权重0.7，稀疏向量权重0.3

        # 执行混合检索
        results = self.collection.hybrid_search(
            reqs=[dense_request, sparse_request],
            rerank=reranker,
            limit=top_k,
            expr=expr,
            output_fields=["doc_id", "parent_id", "content", "source", "medicine_type", "manufacturer", "metadata"]
        )

        # 解析结果
        formatted_results = []
        for hits in results:
            for hit in hits:
                formatted_results.append({
                    'doc_id': hit.entity.get('doc_id'),
                    'parent_id': hit.entity.get('parent_id'),
                    'content': hit.entity.get('content'),
                    'source': hit.entity.get('source'),
                    'medicine_type': hit.entity.get('medicine_type'),
                    'manufacturer': hit.entity.get('manufacturer'),
                    'metadata': hit.entity.get('metadata'),
                    'score': hit.score
                })

        return formatted_results

    def dense_search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        source_filter: str = None
    ) -> List[Dict[str, Any]]:
        """
        稠密向量检索

        Args:
            query_vector: 查询向量
            top_k: 返回结果数
            source_filter: 来源过滤

        Returns:
            检索结果列表
        """
        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 16}
        }

        expr = None
        if source_filter:
            expr = f'source == "{source_filter}"'

        results = self.collection.search(
            data=[query_vector],
            anns_field="dense_vector",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["doc_id", "parent_id", "content", "source", "medicine_type", "manufacturer", "metadata"]
        )

        formatted_results = []
        for hits in results:
            for hit in hits:
                formatted_results.append({
                    'doc_id': hit.entity.get('doc_id'),
                    'parent_id': hit.entity.get('parent_id'),
                    'content': hit.entity.get('content'),
                    'source': hit.entity.get('source'),
                    'medicine_type': hit.entity.get('medicine_type'),
                    'manufacturer': hit.entity.get('manufacturer'),
                    'metadata': hit.entity.get('metadata'),
                    'score': hit.score
                })

        return formatted_results

    def delete_by_doc_id(self, doc_id: str) -> int:
        """按文档ID删除（删除所有 parent_id 匹配的切块）"""
        # 按 parent_id 删除，这样会删除该文档的所有切块
        expr = f'parent_id == "{doc_id}"'
        result = self.collection.delete(expr)
        self.collection.flush()
        logger.info(f"删除文档及其所有切块: {doc_id}, 删除数量: {result.delete_count}")
        return result.delete_count

    def delete_by_source(self, source: str) -> int:
        """按来源删除"""
        expr = f'source == "{source}"'
        result = self.collection.delete(expr)
        self.collection.flush()
        logger.info(f"删除来源为 {source} 的文档")
        return result.delete_count

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        if not self.collection:
            return {}

        # 获取总向量数（即切块总数）
        total_vectors = self.collection.num_entities

        # 获取独立的文档数量（通过查询不同的 parent_id）
        try:
            # 查询所有数据获取不同的 parent_id
            results = self.collection.query(
                expr="parent_id != ''",
                output_fields=["parent_id"],
                limit=10000
            )
            unique_parents = set()
            for r in results:
                parent_id = r.get('parent_id', '')
                if parent_id:
                    unique_parents.add(parent_id)

            total_docs = len(unique_parents)

            # 统计药品说明书数量
            medicine_results = self.collection.query(
                expr='source == "medicine"',
                output_fields=["parent_id"],
                limit=10000
            )
            medicine_parents = set()
            for r in medicine_results:
                parent_id = r.get('parent_id', '')
                if parent_id:
                    medicine_parents.add(parent_id)
            medicine_count = len(medicine_parents)

        except Exception as e:
            logger.warning(f"统计文档数量失败: {e}")
            total_docs = total_vectors
            medicine_count = 0

        return {
            "collection_name": self.collection.name,
            "num_entities": total_vectors,
            "total_vectors": total_vectors,
            "total_docs": total_docs,
            "medicine_count": medicine_count
        }


# 全局实例
vector_store = MilvusVectorStore()