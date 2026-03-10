"""MySQL数据库客户端"""
import pymysql
from pymysql.cursors import DictCursor
from typing import List, Dict, Any, Optional
from contextlib import contextmanager
import sys
sys.path.append('..')
from base.config import config
from base.logger import get_logger

logger = get_logger(__name__)


class MySQLClient:
    """MySQL数据库客户端"""

    def __init__(self):
        self.config = config.mysql
        self._connection = None

    def connect(self):
        """建立数据库连接"""
        if self._connection is None or not self._connection.open:
            self._connection = pymysql.connect(
                host=self.config['host'],
                user=self.config['user'],
                password=self.config['password'],
                database=self.config['database'],
                charset=self.config['charset'],
                cursorclass=DictCursor
            )
            logger.info(f"已连接到MySQL数据库: {self.config['database']}")
        return self._connection

    def close(self):
        """关闭数据库连接"""
        if self._connection and self._connection.open:
            self._connection.close()
            logger.info("MySQL数据库连接已关闭")

    @contextmanager
    def get_cursor(self):
        """获取数据库游标"""
        conn = self.connect()
        cursor = conn.cursor()
        try:
            yield cursor
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"数据库操作错误: {e}")
            raise
        finally:
            cursor.close()

    def create_tables(self):
        """创建问答表和会话历史表"""
        # 问答表
        create_qa_table = """
        CREATE TABLE IF NOT EXISTS medicine_qa (
            id INT AUTO_INCREMENT PRIMARY KEY,
            question VARCHAR(500) NOT NULL COMMENT '问题',
            answer TEXT NOT NULL COMMENT '答案',
            category VARCHAR(50) DEFAULT 'general' COMMENT '问题分类',
            keywords VARCHAR(200) COMMENT '关键词',
            source VARCHAR(50) DEFAULT 'manual' COMMENT '来源',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            INDEX idx_keywords (keywords),
            INDEX idx_category (category)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='医疗问答库';
        """

        # 会话历史表
        create_history_table = """
        CREATE TABLE IF NOT EXISTS conversation_history (
            id INT AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(100) NOT NULL COMMENT '会话ID',
            role VARCHAR(20) NOT NULL COMMENT '角色(user/assistant)',
            content TEXT NOT NULL COMMENT '消息内容',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_session (session_id),
            INDEX idx_created (created_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话历史';
        """

        with self.get_cursor() as cursor:
            cursor.execute(create_qa_table)
            cursor.execute(create_history_table)
        logger.info("数据表创建完成")

    def insert_qa(self, question: str, answer: str, category: str = 'general',
                  keywords: str = None, source: str = 'manual') -> int:
        """插入问答对"""
        sql = """
        INSERT INTO medicine_qa (question, answer, category, keywords, source)
        VALUES (%s, %s, %s, %s, %s)
        """
        with self.get_cursor() as cursor:
            cursor.execute(sql, (question, answer, category, keywords, source))
            return cursor.lastrowid

    def batch_insert_qa(self, qa_list: List[Dict[str, Any]]) -> int:
        """批量插入问答对"""
        sql = """
        INSERT INTO medicine_qa (question, answer, category, keywords, source)
        VALUES (%s, %s, %s, %s, %s)
        """
        values = [
            (qa['question'], qa['answer'],
             qa.get('category', 'general'),
             qa.get('keywords'),
             qa.get('source', 'manual'))
            for qa in qa_list
        ]
        with self.get_cursor() as cursor:
            cursor.executemany(sql, values)
            return cursor.rowcount

    def get_all_qa(self) -> List[Dict[str, Any]]:
        """获取所有问答"""
        sql = "SELECT id, question, answer, category, keywords FROM medicine_qa"
        with self.get_cursor() as cursor:
            cursor.execute(sql)
            return cursor.fetchall()

    def get_qa_by_category(self, category: str) -> List[Dict[str, Any]]:
        """按分类获取问答"""
        sql = "SELECT id, question, answer, category, keywords FROM medicine_qa WHERE category = %s"
        with self.get_cursor() as cursor:
            cursor.execute(sql, (category,))
            return cursor.fetchall()

    def delete_qa(self, qa_id: int) -> bool:
        """删除问答"""
        sql = "DELETE FROM medicine_qa WHERE id = %s"
        with self.get_cursor() as cursor:
            cursor.execute(sql, (qa_id,))
            return cursor.rowcount > 0

    def update_qa(self, qa_id: int, question: str = None, answer: str = None,
                  category: str = None, keywords: str = None) -> bool:
        """更新问答"""
        updates = []
        params = []
        if question:
            updates.append("question = %s")
            params.append(question)
        if answer:
            updates.append("answer = %s")
            params.append(answer)
        if category:
            updates.append("category = %s")
            params.append(category)
        if keywords:
            updates.append("keywords = %s")
            params.append(keywords)

        if not updates:
            return False

        params.append(qa_id)
        sql = f"UPDATE medicine_qa SET {', '.join(updates)} WHERE id = %s"

        with self.get_cursor() as cursor:
            cursor.execute(sql, params)
            return cursor.rowcount > 0

    # ========== 会话历史相关 ==========

    def append_to_history(self, session_id: str, role: str, content: str) -> bool:
        """向会话历史追加消息"""
        sql = """
        INSERT INTO conversation_history (session_id, role, content)
        VALUES (%s, %s, %s)
        """
        with self.get_cursor() as cursor:
            cursor.execute(sql, (session_id, role, content))
            return cursor.rowcount > 0

    def get_history(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """获取会话历史"""
        sql = """
        SELECT role, content, created_at
        FROM conversation_history
        WHERE session_id = %s
        ORDER BY created_at ASC
        LIMIT %s
        """
        with self.get_cursor() as cursor:
            cursor.execute(sql, (session_id, limit))
            return cursor.fetchall()

    def clear_history(self, session_id: str) -> bool:
        """清除会话历史"""
        sql = "DELETE FROM conversation_history WHERE session_id = %s"
        with self.get_cursor() as cursor:
            cursor.execute(sql, (session_id,))
            return cursor.rowcount >= 0

    def get_session_count(self, session_id: str) -> int:
        """获取会话消息数量"""
        sql = "SELECT COUNT(*) as count FROM conversation_history WHERE session_id = %s"
        with self.get_cursor() as cursor:
            cursor.execute(sql, (session_id,))
            result = cursor.fetchone()
            return result['count'] if result else 0


# 全局客户端实例
mysql_client = MySQLClient()