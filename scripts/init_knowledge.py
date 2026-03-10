"""初始化知识库默认数据"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_qa.core.rag_system import rag_system
from pathlib import Path


def init_knowledge_base():
    """初始化知识库，导入默认医药文档"""
    print("正在初始化知识库...")

    # 初始化RAG系统
    rag_system.initialize()

    # 获取统计信息
    stats = rag_system.vector_store.get_stats()
    print(f"当前知识库状态: 文档数={stats.get('total_docs', 0)}, 向量数={stats.get('total_vectors', 0)}")

    # 如果已有数据，跳过
    if stats.get('total_docs', 0) > 0:
        print("知识库已有数据，跳过初始化")
        return

    # 默认医药文档目录
    data_dir = Path(__file__).parent.parent / 'data' / 'medicine_data'

    if not data_dir.exists():
        print(f"数据目录不存在: {data_dir}")
        return

    # 导入所有txt文件
    for file_path in data_dir.glob('*.txt'):
        try:
            print(f"正在导入: {file_path.name}")

            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # 添加文档
            doc = {
                'doc_id': file_path.stem,
                'content': content,
                'source': 'medicine',
                'metadata': {
                    'filename': file_path.name,
                    'type': '药品说明书'
                }
            }

            count = rag_system.add_documents([doc], source='medicine')
            print(f"  导入成功: {count} 个切块")

        except Exception as e:
            print(f"  导入失败: {e}")

    # 最终统计
    stats = rag_system.vector_store.get_stats()
    print(f"\n初始化完成!")
    print(f"文档数: {stats.get('total_docs', 0)}")
    print(f"向量数: {stats.get('total_vectors', 0)}")


if __name__ == '__main__':
    init_knowledge_base()