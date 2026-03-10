"""医疗文本预处理模块"""
import re
import jieba
from typing import List, Set, Dict
from pathlib import Path
import sys
sys.path.append('..')
from base.logger import get_logger

logger = get_logger(__name__)

# 医疗专业词典
MEDICAL_TERMS = [
    # 药品名称
    "阿司匹林", "布洛芬", "对乙酰氨基酚", "头孢", "阿莫西林", "青霉素",
    "奥美拉唑", "雷贝拉唑", "兰索拉唑", "西咪替丁", "法莫替丁",
    "硝苯地平", "氨氯地平", "缬沙坦", "氯沙坦", "卡托普利",
    "二甲双胍", "格列美脲", "胰岛素", "格列齐特",
    "氯雷他定", "西替利嗪", "扑尔敏", "苯海拉明",
    "红霉素", "克拉霉素", "阿奇霉素", "罗红霉素",
    # 疾病名称
    "高血压", "糖尿病", "冠心病", "心绞痛", "心肌梗死",
    "胃溃疡", "十二指肠溃疡", "胃炎", "胃食管反流",
    "支气管炎", "肺炎", "哮喘", "慢性阻塞性肺疾病",
    "肝炎", "肝硬化", "脂肪肝", "胆囊炎",
    "肾炎", "肾衰竭", "尿路感染",
    "感冒", "流感", "发热", "咳嗽", "头痛",
    # 症状术语
    "不良反应", "副作用", "禁忌症", "适应症", "用法用量",
    "药物相互作用", "注意事项", "过敏反应", "皮疹", "恶心",
    "呕吐", "腹泻", "便秘", "头晕", "嗜睡",
    # 医学术语
    "口服", "静脉注射", "肌肉注射", "皮下注射", "外用",
    "片剂", "胶囊", "注射剂", "颗粒", "糖浆",
    "成人剂量", "儿童剂量", "老年剂量", "孕妇禁用",
]


def load_medical_dict(dict_path: str = None):
    """
    加载医疗词典到jieba

    Args:
        dict_path: 自定义词典路径
    """
    # 加载内置医疗术语
    for term in MEDICAL_TERMS:
        jieba.add_word(term)

    # 加载自定义词典
    if dict_path and Path(dict_path).exists():
        jieba.load_userdict(dict_path)
        logger.info(f"已加载自定义词典: {dict_path}")


def preprocess_text(text: str) -> str:
    """
    文本预处理

    Args:
        text: 原始文本

    Returns:
        预处理后的文本
    """
    if not text:
        return ""

    # 移除多余空白
    text = re.sub(r'\s+', ' ', text.strip())

    # 移除特殊字符（保留中文、英文、数字、常用标点）
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：""''（）【】\-\s]', '', text)

    # 统一全角转半角
    text = _full_to_half(text)

    return text


def _full_to_half(text: str) -> str:
    """全角转半角"""
    result = []
    for char in text:
        code = ord(char)
        if code == 0x3000:  # 全角空格
            result.append(' ')
        elif 0xFF01 <= code <= 0xFF5E:  # 全角字符
            result.append(chr(code - 0xFEE0))
        else:
            result.append(char)
    return ''.join(result)


def tokenize(text: str) -> List[str]:
    """
    分词

    Args:
        text: 文本

    Returns:
        分词结果列表
    """
    text = preprocess_text(text)
    return list(jieba.cut(text))


def extract_keywords(text: str, top_k: int = 10) -> List[str]:
    """
    提取关键词

    Args:
        text: 文本
        top_k: 返回关键词数量

    Returns:
        关键词列表
    """
    import jieba.analyse

    text = preprocess_text(text)
    keywords = jieba.analyse.extract_tags(text, topK=top_k)
    return keywords


def remove_stopwords(tokens: List[str], stopwords: Set[str] = None) -> List[str]:
    """
    移除停用词

    Args:
        tokens: 分词列表
        stopwords: 停用词集合

    Returns:
        移除停用词后的列表
    """
    if stopwords is None:
        stopwords = DEFAULT_STOPWORDS

    return [t for t in tokens if t not in stopwords and len(t.strip()) > 0]


# 默认停用词
DEFAULT_STOPWORDS = {
    "的", "了", "是", "在", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "那", "什么", "他", "她", "它", "们", "这个", "那个", "这些", "那些",
    "可以", "能", "应该", "必须", "需要", "请", "想", "知道", "怎么", "如何", "为什么",
    "吗", "呢", "啊", "吧", "哦", "嗯", "呀", "哎", "唉",
}


def extract_medicine_entities(text: str) -> Dict[str, List[str]]:
    """
    提取医疗实体

    Args:
        text: 文本

    Returns:
        提取的实体字典
    """
    entities = {
        'medicines': [],
        'diseases': [],
        'symptoms': [],
        'dosages': []
    }

    tokens = tokenize(text)

    # 识别药品名称
    medicine_set = set(MEDICAL_TERMS[:30])  # 前30个是药品名
    for token in tokens:
        if token in medicine_set:
            entities['medicines'].append(token)

    # 识别疾病名称
    disease_set = set(MEDICAL_TERMS[30:50])  # 疾病名
    for token in tokens:
        if token in disease_set:
            entities['diseases'].append(token)

    # 识别剂量（数字+单位）
    dosage_pattern = r'\d+(\.\d+)?\s*(mg|g|ml|片|粒|次|日|天)'
    dosages = re.findall(dosage_pattern, text, re.IGNORECASE)
    entities['dosages'] = [d[0] for d in dosages]

    return entities