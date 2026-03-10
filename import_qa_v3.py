"""
导入问答数据到Milvus向量库 - 使用简单的假模块
"""
import sys
import os
import types

# 创建简单的假模块类
def create_fake_module(name):
    """创建假模块"""
    m = types.ModuleType(name)
    m.__file__ = f"<fake {name}>"
    m.__version__ = "2.15.0"
    m.__path__ = []
    return m

# 创建tensorflow及其子模块
tf_main = create_fake_module('tensorflow')
tf_data = create_fake_module('tensorflow.data')
tf_keras = create_fake_module('tensorflow.keras')
tf_nn = create_fake_module('tensorflow.nn')
tf_math = create_fake_module('tensorflow.math')
tf_initializers = create_fake_module('tensorflow.initializers')
tf_optimizers = create_fake_module('tensorflow.optimizers')
tf_losses = create_fake_module('tensorflow.losses')
tf_metrics = create_fake_module('tensorflow.metrics')
tf_train = create_fake_module('tensorflow.train')
tf_saved_model = create_fake_module('tensorflow.saved_model')
tf_lite = create_fake_module('tensorflow.lite')
tf_compat = create_fake_module('tensorflow.compat')
tf_compat_v1 = create_fake_module('tensorflow.compat.v1')
tf_python = create_fake_module('tensorflow.python')
tf_pywrap = create_fake_module('tensorflow.python.pywrap_tensorflow')
tf_internal = create_fake_module('tensorflow.python._pywrap_tensorflow_internal')

# 添加data.Dataset等常用属性
tf_data.Dataset = object
tf_main.data = tf_data
tf_main.keras = tf_keras
tf_main.nn = tf_nn
tf_main.math = tf_math
tf_main.initializers = tf_initializers
tf_main.optimizers = tf_optimizers
tf_main.losses = tf_losses
tf_main.metrics = tf_metrics
tf_main.train = tf_train
tf_main.saved_model = tf_saved_model
tf_main.lite = tf_lite
tf_main.compat = tf_compat
tf_compat.v1 = tf_compat_v1
tf_main.python = tf_python
tf_python.pywrap_tensorflow = tf_pywrap
tf_pywrap._pywrap_tensorflow_internal = tf_internal

# 注册到sys.modules
sys.modules['tensorflow'] = tf_main
sys.modules['tensorflow.data'] = tf_data
sys.modules['tensorflow.keras'] = tf_keras
sys.modules['tensorflow.nn'] = tf_nn
sys.modules['tensorflow.math'] = tf_math
sys.modules['tensorflow.initializers'] = tf_initializers
sys.modules['tensorflow.optimizers'] = tf_optimizers
sys.modules['tensorflow.losses'] = tf_losses
sys.modules['tensorflow.metrics'] = tf_metrics
sys.modules['tensorflow.train'] = tf_train
sys.modules['tensorflow.saved_model'] = tf_saved_model
sys.modules['tensorflow.lite'] = tf_lite
sys.modules['tensorflow.compat'] = tf_compat
sys.modules['tensorflow.compat.v1'] = tf_compat_v1
sys.modules['tensorflow.python'] = tf_python
sys.modules['tensorflow.python.pywrap_tensorflow'] = tf_pywrap
sys.modules['tensorflow.python._pywrap_tensorflow_internal'] = tf_internal

# 环境变量
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import csv
import jieba
from collections import Counter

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