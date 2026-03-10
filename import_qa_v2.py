"""
导入问答数据到Milvus向量库 - 完整假模块版本
"""
import sys
import os
import types

# 创建完整的假tensorflow模块
class FakeModule:
    def __init__(self, name="tensorflow"):
        self.__name__ = name
        self.__file__ = f"<fake {name}>"
        self.__package__ = name
        self.__version__ = "2.15.0"
        self.__path__ = []
        self.__spec__ = types.SimpleNamespace(
            name=name,
            loader=None,
            origin=f"<fake {name}>",
            cached=None,
            has_location=False,
            submodule_search_locations=[]
        )
        # 常用属性
        self.data = FakeModule(f"{name}.data")
        self.keras = FakeModule(f"{name}.keras")
        self.nn = FakeModule(f"{name}.nn")
        self.math = FakeModule(f"{name}.math")
        self.initializers = FakeModule(f"{name}.initializers")
        self.optimizers = FakeModule(f"{name}.optimizers")
        self.losses = FakeModule(f"{name}.losses")
        self.metrics = FakeModule(f"{name}.metrics")
        self.train = FakeModule(f"{name}.train")
        self.saved_model = FakeModule(f"{name}.saved_model")
        self.lite = FakeModule(f"{name}.lite")
        self.compat = FakeModule(f"{name}.compat")
        self.compat.v1 = FakeModule(f"{name}.compat.v1")
        self.python = FakeModule(f"{name}.python")
        self.python.pywrap_tensorflow = FakeModule(f"{name}.python.pywrap_tensorflow")
        self.python._pywrap_tensorflow_internal = FakeModule(f"{name}.python._pywrap_tensorflow_internal")

    def __getattr__(self, name):
        return FakeModule(f"{self.__name__}.{name}")

    def __call__(self, *args, **kwargs):
        return self

    def __iter__(self):
        return iter([])

# 创建并注册假模块
fake_tf = FakeModule("tensorflow")

# 注册所有必要的假模块
sys.modules['tensorflow'] = fake_tf
sys.modules['tensorflow.data'] = fake_tf.data
sys.modules['tensorflow.keras'] = fake_tf.keras
sys.modules['tensorflow.nn'] = fake_tf.nn
sys.modules['tensorflow.math'] = fake_tf.math
sys.modules['tensorflow.initializers'] = fake_tf.initializers
sys.modules['tensorflow.optimizers'] = fake_tf.optimizers
sys.modules['tensorflow.losses'] = fake_tf.losses
sys.modules['tensorflow.metrics'] = fake_tf.metrics
sys.modules['tensorflow.train'] = fake_tf.train
sys.modules['tensorflow.saved_model'] = fake_tf.saved_model
sys.modules['tensorflow.lite'] = fake_tf.lite
sys.modules['tensorflow.compat'] = fake_tf.compat
sys.modules['tensorflow.compat.v1'] = fake_tf.compat.v1
sys.modules['tensorflow.python'] = fake_tf.python
sys.modules['tensorflow.python.pywrap_tensorflow'] = fake_tf.python.pywrap_tensorflow
sys.modules['tensorflow.python._pywrap_tensorflow_internal'] = fake_tf.python._pywrap_tensorflow_internal

# 环境变量
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import csv
import jieba
from collections import Counter
import numpy as np

from base.config import config
from rag_qa.core.vector_store import vector_store

QUESTION_FILE = r"D:\Edu_Project\question.txt"
ANSWER_FILE = r"D:\Edu_Project\answer.txt"

def load_questions(filepath):
    questions = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 2:
                questions[row[0]] = row[1]
    return questions

def load_answers(filepath):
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
    return answers

def merge_qa_data(questions, answers, max_items=None):
    qa_data = []
    for qid, question in questions.items():
        if qid in answers:
            combined = "\n".join([ans[:500] for ans in answers[qid][:2]])
            qa_data.append({
                'id': qid,
                'question': question,
                'answer': combined,
                'content': f"问题: {question}\n回答: {combined}"
            })
    return qa_data[:max_items] if max_items else qa_data

def generate_sparse_vector(text):
    tokens = list(jieba.cut(text))
    counts = Counter(tokens)
    return {abs(hash(t)) % 100000: float(c) for t, c in counts.items()}

def load_model():
    from sentence_transformers import SentenceTransformer
    model_path = str(config.models_dir / 'bge-m3')
    print(f"加载模型: {model_path}")
    return SentenceTransformer(model_path)

def run_import(limit=100, batch=50):
    print("=" * 60)
    print("问答数据导入工具")
    print("=" * 60)

    print("\n[1] 加载数据...")
    questions = load_questions(QUESTION_FILE)
    answers = load_answers(ANSWER_FILE)
    print(f"问题: {len(questions)}, 答案: {len(answers)}")

    print("\n[2] 合并数据...")
    qa_data = merge_qa_data(questions, answers, max_items=limit)
    print(f"合并后: {len(qa_data)} 条")

    print("\n[3] 连接Milvus...")
    vector_store.connect()
    vector_store.create_collection(drop_if_exists=False)
    vector_store.load_collection()

    print("\n[4] 加载模型...")
    model = load_model()

    print("\n[5] 开始导入...")
    total = len(qa_data)
    success = 0

    for i in range(0, total, batch):
        batch_data = qa_data[i:i+batch]

        documents = []
        contents = []
        for item in batch_data:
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

        vectors = model.encode(contents, normalize_embeddings=True).tolist()
        sparse_vecs = [generate_sparse_vector(c) for c in contents]

        vector_store.insert_documents(documents, vectors, sparse_vecs)
        success += len(batch_data)

        if (i + batch) % 500 == 0 or i + batch >= total:
            print(f"进度: {min(i+batch, total)}/{total}")

    print(f"\n导入完成! 成功: {success}")
    return success

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--batch', type=int, default=50)
    args = parser.parse_args()
    run_import(limit=args.limit, batch=args.batch)