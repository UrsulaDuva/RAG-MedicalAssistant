"""配置解析模块 - 支持环境变量替换"""
import os
import re
import configparser
from pathlib import Path
from typing import List, Dict, Any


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
        config_path = Path(__file__).parent.parent / 'config.ini'
        self._config = configparser.ConfigParser(
            interpolation=EnvInterpolation()
        )

        if config_path.exists():
            self._config.read(config_path, encoding='utf-8')
        else:
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

    @property
    def mysql(self) -> Dict[str, Any]:
        """MySQL配置"""
        return {
            'host': self._config.get('mysql', 'host', fallback='localhost'),
            'port': self._config.getint('mysql', 'port', fallback=3306),
            'user': self._config.get('mysql', 'user', fallback='root'),
            'password': self._config.get('mysql', 'password', fallback=''),
            'database': self._config.get('mysql', 'database', fallback='medical_qa'),
            'charset': 'utf8mb4'
        }

    @property
    def redis(self) -> Dict[str, Any]:
        """Redis配置"""
        return {
            'host': self._config.get('redis', 'host', fallback='localhost'),
            'port': self._config.getint('redis', 'port', fallback=6379),
            'password': self._config.get('redis', 'password', fallback=None) or None,
            'db': self._config.getint('redis', 'db', fallback=0)
        }

    @property
    def milvus(self) -> Dict[str, Any]:
        """Milvus配置"""
        return {
            'host': self._config.get('milvus', 'host', fallback='localhost'),
            'port': self._config.get('milvus', 'port', fallback='19530'),
            'database_name': self._config.get('milvus', 'database_name', fallback='medical'),
            'collection_name': self._config.get('milvus', 'collection_name', fallback='medicine_rag')
        }

    @property
    def llm(self) -> Dict[str, Any]:
        """LLM配置"""
        return {
            'model': self._config.get('llm', 'model', fallback='qwen-plus'),
            'dashscope_api_key': self._config.get('llm', 'dashscope_api_key', fallback=''),
            'dashscope_base_url': self._config.get('llm', 'dashscope_base_url',
                                                  fallback='https://dashscope.aliyuncs.com/compatible-mode/v1')
        }

    @property
    def retrieval(self) -> Dict[str, Any]:
        """检索配置"""
        return {
            'parent_chunk_size': self._config.getint('retrieval', 'parent_chunk_size', fallback=1200),
            'child_chunk_size': self._config.getint('retrieval', 'child_chunk_size', fallback=300),
            'chunk_overlap': self._config.getint('retrieval', 'chunk_overlap', fallback=50),
            'retrieval_k': self._config.getint('retrieval', 'retrieval_k', fallback=5),
            'candidate_m': self._config.getint('retrieval', 'candidate_m', fallback=3)
        }

    @property
    def app(self) -> Dict[str, Any]:
        """应用配置"""
        import json
        valid_sources_str = self._config.get('app', 'valid_sources', fallback='["medicine", "guide", "instruction"]')
        try:
            valid_sources = json.loads(valid_sources_str)
        except:
            valid_sources = ["medicine", "guide", "instruction"]

        return {
            'valid_sources': valid_sources,
            'customer_service_phone': self._config.get('app', 'customer_service_phone', fallback='400-123-4567')
        }

    @property
    def base_dir(self) -> Path:
        """项目根目录"""
        return Path(__file__).parent.parent

    @property
    def data_dir(self) -> Path:
        """数据目录"""
        return self.base_dir / 'data'

    @property
    def models_dir(self) -> Path:
        """模型目录"""
        return self.base_dir / 'rag_qa' / 'models'

    def get(self, section: str, key: str, fallback: Any = None) -> Any:
        """获取配置值"""
        return self._config.get(section, key, fallback=fallback)


# 全局配置实例
config = Config()