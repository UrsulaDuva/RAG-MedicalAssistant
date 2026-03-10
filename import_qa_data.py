"""
导入问答数据到Milvus向量库 - 使用sentence-transformers
"""
import sys
import os

# 在任何导入之前完全阻止tensorflow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# 创建假的tensorflow模块
class FakeModule:
    __version__ = "0.0.0"
    __spec__ = None
    def __getattr__(self, name):
        return FakeModule()
    def __call__(self, *args, **kwargs):
        return FakeModule()

# 在导入transformers之前注入假模块
sys.modules['tensorflow'] = FakeModule()
sys.modules['tensorflow.python'] = FakeModule()
sys.modules['tensorflow.python.pywrap_tensorflow'] = FakeModule()
sys.modules['tensorflow.python._pywrap_tensorflow_internal'] = FakeModule()
sys.modules['tensorflow.compiler'] = FakeModule()
sys.modules['tensorflow.core'] = FakeModule()
sys.modules['tensorflow.lite'] = FakeModule()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import csv
import jieba
from collections import Counter
import numpy as np

from base.config import config
from base.logger import get_logger
from rag_qa.core.vector_store import vector_store

logger = get_logger(__name__)

QUESTION_FILE = r"D:\Edu_Project\question.txt"
ANSWER_FILE = r"D:\Edu_Project\answer.txt"
BATCH_SIZE = 50


def load_questions(filepath: str) -> dict:
    questions = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 2:
                questions[row[0]] = row[1]
    print(f"加载问题: {len(questions)} 条")
    return questions


def load_answers(filepath: str) -> dict:
    answers = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 3:
                qid = row[1]
                if qid not in answers:
                    answers[qid] = []
                answers[qid].append(row[2])
    print(f"加载答案: {len(answers)} 条")
    return answers


def merge_qa_data(questions: dict, answers: dict, max_items: int = None) -> list:
    qa_data = []
    for qid, question in questions.items():
        if qid in answers:
            combined_answer = "\n".join([ans[:500] for ans in answers[qid][:2]])
            qa_data.append({
                'id': qid,
                'question': question,
                'answer': combined_answer,
                'content': f"问题: {question}\n回答: {combined_answer}"
            })
    if max_items:
        qa_data = qa_data[:max_items]
    print(f"合并问答对: {len(qa_data)} 条")
    return qa_data


def generate_sparse_vector(text: str) -> dict:
    tokens = list(jieba.cut(text))
    token_counts = Counter(tokens)
    sparse_vec = {}
    for token, count in token_counts.items():
        idx = abs(hash(token)) % 100000
        sparse_vec[idx] = float(count)
    return sparse_vec


def load_embedding_model():
    """使用sentence-transformers加载模型"""
    from sentence_transformers import SentenceTransformer
    model_path = str(config.models_dir / 'bge-m3')
    print(f"加载模型: {model_path}")
    model = SentenceTransformer(model_path)
    print("模型加载完成")
    return model


def import_to_milvus(qa_data: list, batch_size: int = 50):
    print("初始化Milvus连接...")
    vector_store.connect()
    vector_store.create_collection(drop_if_exists=False)
    vector_store.load_collection()

    print("初始化嵌入模型...")
    model = load_embedding_model()

    total = len(qa_data)
    print(f"开始导入 {total} 条数据...")

    success_count = 0
    error_count = 0

    for i in range(0, total, batch_size):
        batch = qa_data[i:i+batch_size]

        try:
            documents = []
            contents = []

            for item in batch:
                content = item['content'][:5000]
                contents.append(content)
                documents.append({
                    'doc_id': f"qa_{item['id']}",
                    'parent_id': '',
                    'content': content,
                    'source': 'qa_knowledge',
                    'medicine_type': '',
                    'manufacturer': '',
                    'metadata': {'question': item['question'][:200]}
                })

            # 生成向量
            vectors = model.encode(contents, normalize_embeddings=True)
            vectors = vectors.tolist()

            # 生成稀疏向量
            sparse_vectors = [generate_sparse_vector(c) for c in contents]

            # 插入数据
            vector_store.insert_documents(documents, vectors, sparse_vectors)

            success_count += len(batch)

            progress = min(i + batch_size, total)
            if progress % 500 == 0 or progress >= total:
                percent = progress / total * 100
                print(f"进度: {progress}/{total} ({percent:.1f}%)")

        except Exception as e:
            print(f"批次 {i}-{i+batch_size} 导入失败: {e}")
            error_count += len(batch)

    print(f"导入完成! 成功: {success_count}, 失败: {error_count}")
    return success_count, error_count


def main():
    import argparse
    parser = argparse.ArgumentParser(description='导入问答数据到Milvus')
    parser.add_argument('--limit', type=int, default=None, help='限制导入数量')
    parser.add_argument('--batch', type=int, default=50, help='批处理大小')
    args = parser.parse_args()

    print("=" * 60)
    print("问答数据导入工具")
    print("=" * 60)

    print("\n[1/4] 加载问题数据...")
    questions = load_questions(QUESTION_FILE)

    print("[2/4] 加载答案数据...")
    answers = load_answers(ANSWER_FILE)

    print("[3/4] 合并问答数据...")
    qa_data = merge_qa_data(questions, answers, max_items=args.limit)

    print("[4/4] 导入到Milvus向量库...")
    success, error = import_to_milvus(qa_data, batch_size=args.batch)

    print("\n" + "=" * 60)
    print(f"导入完成! 成功: {success} 条, 失败: {error} 条")
    print("=" * 60)


if __name__ == "__main__":
    main()