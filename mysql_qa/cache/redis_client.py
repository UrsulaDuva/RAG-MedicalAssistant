"""Redis缓存客户端"""
import redis
import json
from typing import Any, Optional, List
import sys
sys.path.append('..')
from base.config import config
from base.logger import get_logger

logger = get_logger(__name__)


class RedisClient:
    """Redis缓存客户端"""

    def __init__(self):
        self.config = config.redis
        self._client = None

    def connect(self):
        """建立Redis连接"""
        if self._client is None:
            self._client = redis.Redis(
                host=self.config['host'],
                port=self.config['port'],
                password=self.config['password'],
                db=self.config['db'],
                decode_responses=True
            )
            # 测试连接
            try:
                self._client.ping()
                logger.info(f"已连接到Redis: {self.config['host']}:{self.config['port']}")
            except redis.ConnectionError as e:
                logger.error(f"Redis连接失败: {e}")
                raise
        return self._client

    def close(self):
        """关闭Redis连接"""
        if self._client:
            self._client.close()
            logger.info("Redis连接已关闭")

    @property
    def client(self) -> redis.Redis:
        """获取Redis客户端"""
        if self._client is None:
            self.connect()
        return self._client

    def set(self, key: str, value: Any, expire: int = None) -> bool:
        """
        设置缓存

        Args:
            key: 缓存键
            value: 缓存值（自动序列化）
            expire: 过期时间（秒）
        """
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)

        if expire:
            return self.client.setex(key, expire, value)
        return self.client.set(key, value)

    def get(self, key: str) -> Optional[Any]:
        """获取缓存"""
        value = self.client.get(key)
        if value is None:
            return None

        # 尝试解析JSON
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value

    def delete(self, key: str) -> bool:
        """删除缓存"""
        return bool(self.client.delete(key))

    def delete_pattern(self, pattern: str) -> int:
        """删除匹配模式的所有键"""
        keys = self.client.keys(pattern)
        if keys:
            return self.client.delete(*keys)
        return 0

    def exists(self, key: str) -> bool:
        """检查键是否存在"""
        return bool(self.client.exists(key))

    def set_expire(self, key: str, seconds: int) -> bool:
        """设置过期时间"""
        return self.client.expire(key, seconds)

    def get_ttl(self, key: str) -> int:
        """获取剩余过期时间"""
        return self.client.ttl(key)

    # ========== 问答缓存相关 ==========

    def cache_qa_result(self, query: str, result: dict, expire: int = 3600):
        """
        缓存问答结果

        Args:
            query: 用户查询
            result: 问答结果
            expire: 过期时间（秒），默认1小时
        """
        cache_key = f"qa:result:{hash(query)}"
        return self.set(cache_key, result, expire)

    def get_cached_qa_result(self, query: str) -> Optional[dict]:
        """获取缓存的问答结果"""
        cache_key = f"qa:result:{hash(query)}"
        return self.get(cache_key)

    # ========== 会话缓存相关 ==========

    def cache_session(self, session_id: str, data: dict, expire: int = 7200):
        """
        缓存会话数据

        Args:
            session_id: 会话ID
            data: 会话数据
            expire: 过期时间（秒），默认2小时
        """
        cache_key = f"session:{session_id}"
        return self.set(cache_key, data, expire)

    def get_session(self, session_id: str) -> Optional[dict]:
        """获取会话数据"""
        cache_key = f"session:{session_id}"
        return self.get(cache_key)

    def delete_session(self, session_id: str) -> bool:
        """删除会话"""
        cache_key = f"session:{session_id}"
        return self.delete(cache_key)

    def append_to_history(self, session_id: str, message: dict) -> bool:
        """
        向会话历史追加消息

        Args:
            session_id: 会话ID
            message: 消息内容
        """
        cache_key = f"history:{session_id}"
        history = self.get(cache_key) or []
        history.append(message)
        return self.set(cache_key, history, expire=7200)

    def get_history(self, session_id: str) -> List[dict]:
        """获取会话历史"""
        cache_key = f"history:{session_id}"
        return self.get(cache_key) or []

    def clear_history(self, session_id: str) -> bool:
        """清除会话历史"""
        cache_key = f"history:{session_id}"
        return self.delete(cache_key)


# 全局客户端实例
redis_client = RedisClient()