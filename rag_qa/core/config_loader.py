#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
配置加载模块 - 支持环境变量替换
"""

import os
import re
import configparser
from pathlib import Path
from typing import Any, Optional


class EnvInterpolation(configparser.BasicInterpolation):
    """支持环境变量的配置插值"""

    def before_get(self, parser, section, option, value, defaults):
        # 处理 ${ENV_VAR:default} 格式
        pattern = r'\$\{([^}:]+)(?::([^}]*))?\}'

        def replace_env(match):
            env_var = match.group(1)
            default = match.group(2) if match.group(2) is not None else ''
            return os.environ.get(env_var, default)

        return re.sub(pattern, replace_env, value)


class Config:
    """配置管理类"""

    _instance = None
    _config = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._config is None:
            self._load_config()

    def _load_config(self):
        """加载配置文件"""
        config_path = Path(__file__).parent.parent / "config.ini"

        self._config = configparser.ConfigParser(
            interpolation=EnvInterpolation()
        )
        self._config.read(config_path, encoding='utf-8')

    def get(self, section: str, key: str, fallback: Any = None) -> Optional[str]:
        """获取配置值"""
        try:
            return self._config.get(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError):
            return fallback

    def getint(self, section: str, key: str, fallback: int = 0) -> int:
        """获取整数配置值"""
        try:
            return self._config.getint(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return fallback

    def getfloat(self, section: str, key: str, fallback: float = 0.0) -> float:
        """获取浮点数配置值"""
        try:
            return self._config.getfloat(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return fallback

    def getboolean(self, section: str, key: str, fallback: bool = False) -> bool:
        """获取布尔配置值"""
        try:
            return self._config.getboolean(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return fallback

    def getlist(self, section: str, key: str, fallback: list = None) -> list:
        """获取列表配置值"""
        if fallback is None:
            fallback = []
        try:
            value = self._config.get(section, key)
            # 解析 JSON 格式的列表字符串
            import json
            return json.loads(value)
        except (configparser.NoSectionError, configparser.NoOptionError, json.JSONDecodeError):
            return fallback

    @property
    def mysql(self) -> dict:
        """MySQL 配置"""
        return {
            'host': self.get('mysql', 'host', 'localhost'),
            'port': self.getint('mysql', 'port', 3306),
            'user': self.get('mysql', 'user', 'root'),
            'password': self.get('mysql', 'password', ''),
            'database': self.get('mysql', 'database', 'medical_qa')
        }

    @property
    def redis(self) -> dict:
        """Redis 配置"""
        return {
            'host': self.get('redis', 'host', 'localhost'),
            'port': self.getint('redis', 'port', 6379),
            'password': self.get('redis', 'password', ''),
            'db': self.getint('redis', 'db', 0)
        }

    @property
    def milvus(self) -> dict:
        """Milvus 配置"""
        return {
            'host': self.get('milvus', 'host', 'localhost'),
            'port': self.getint('milvus', 'port', 19530),
            'database_name': self.get('milvus', 'database_name', 'medical'),
            'collection_name': self.get('milvus', 'collection_name', 'medicine_rag')
        }

    @property
    def llm(self) -> dict:
        """LLM 配置"""
        return {
            'model': self.get('llm', 'model', 'qwen3.5-plus'),
            'api_key': self.get('llm', 'dashscope_api_key', ''),
            'base_url': self.get('llm', 'dashscope_base_url', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
        }

    @property
    def retrieval(self) -> dict:
        """检索配置"""
        return {
            'parent_chunk_size': self.getint('retrieval', 'parent_chunk_size', 1200),
            'child_chunk_size': self.getint('retrieval', 'child_chunk_size', 300),
            'chunk_overlap': self.getint('retrieval', 'chunk_overlap', 50),
            'retrieval_k': self.getint('retrieval', 'retrieval_k', 5),
            'candidate_m': self.getint('retrieval', 'candidate_m', 3)
        }

    @property
    def app(self) -> dict:
        """应用配置"""
        return {
            'valid_sources': self.getlist('app', 'valid_sources', ["medicine", "guide", "instruction"]),
            'customer_service_phone': self.get('app', 'customer_service_phone', '400-123-4567')
        }


# 全局配置实例
config = Config()


if __name__ == "__main__":
    # 测试配置加载
    print("MySQL 配置:", config.mysql)
    print("Redis 配置:", config.redis)
    print("Milvus 配置:", config.milvus)
    print("LLM 配置:", {**config.llm, 'api_key': '***'})
    print("检索配置:", config.retrieval)
    print("应用配置:", config.app)