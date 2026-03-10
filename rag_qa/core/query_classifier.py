"""查询意图分类模块"""
import re
from typing import Tuple, Optional
import sys
sys.path.append('..')
from base.config import config
from base.logger import get_logger

logger = get_logger(__name__)


class QueryClassifier:
    """查询意图分类器"""

    def __init__(self, model_path: str = None):
        """
        初始化分类器

        Args:
            model_path: BERT模型路径
        """
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.classifier = None

        # 尝试加载模型
        if model_path:
            self._load_model()

    def _load_model(self):
        """加载BERT分类模型"""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            self.model.eval()

            # 标签映射
            self.label_map = {
                0: "通用健康知识",
                1: "专业用药咨询"
            }

            logger.info(f"BERT分类模型加载完成: {self.model_path}")
        except Exception as e:
            logger.warning(f"BERT模型加载失败: {e}，将使用规则分类")
            self.model = None
            self.tokenizer = None

    def classify(self, query: str) -> Tuple[str, float]:
        """
        分类查询意图

        Args:
            query: 用户查询

        Returns:
            (意图类别, 置信度)
        """
        # 如果有BERT模型，使用模型分类
        if self.model:
            return self._model_classify(query)

        # 否则使用规则分类
        return self._rule_classify(query)

    def _model_classify(self, query: str) -> Tuple[str, float]:
        """使用BERT模型分类"""
        import torch

        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=128)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()

        return self.label_map[predicted_class], confidence

    def _rule_classify(self, query: str) -> Tuple[str, float]:
        """使用规则分类"""

        # 专业用药咨询关键词
        professional_keywords = [
            '剂量', '用法', '用量', '怎么吃', '怎么服用', '吃几粒', '吃多少',
            '副作用', '不良反应', '禁忌', '过敏', '相互作用',
            '孕妇', '儿童', '老人', '哺乳期', '怀孕',
            '阿司匹林', '布洛芬', '头孢', '阿莫西林', '感冒药', '抗生素',
            '说明书', '药效', '疗程', '服药', '用药',
            '胶囊', '片剂', '注射', '外用',
            '高血压', '糖尿病', '心脏病', '肝功能', '肾功能'
        ]

        # 通用健康知识关键词
        general_keywords = [
            '天气', '运动', '饮食', '睡眠', '心情', '情绪',
            '感冒', '发烧', '咳嗽', '头疼', '流鼻涕',
            '健康', '养生', '保健', '预防', '营养',
            '水果', '蔬菜', '喝水', '休息',
            '怎么预防', '怎么办', '如何预防'
        ]

        # 计算关键词匹配
        professional_score = sum(1 for kw in professional_keywords if kw in query)
        general_score = sum(1 for kw in general_keywords if kw in query)

        # 判断
        if professional_score > general_score:
            confidence = min(0.9, 0.6 + professional_score * 0.1)
            return "专业用药咨询", confidence
        elif general_score > professional_score:
            confidence = min(0.9, 0.6 + general_score * 0.1)
            return "通用健康知识", confidence
        else:
            # 默认为专业咨询（更安全）
            return "专业用药咨询", 0.5

    def is_greeting(self, query: str) -> bool:
        """检测是否是问候语"""
        greetings = ['你好', '您好', 'hi', 'hello', '嗨', '早上好', '下午好', '晚上好']
        query_lower = query.lower().strip()
        return query_lower in greetings or any(g in query_lower for g in greetings)

    def is_identity_question(self, query: str) -> bool:
        """检测是否是身份问题"""
        patterns = ['你是谁', '你是什么', '你叫什么', '介绍一下你自己', '你的名字']
        query_lower = query.lower()
        return any(p in query_lower for p in patterns)

    def is_thank_you(self, query: str) -> bool:
        """检测是否是感谢"""
        thanks = ['谢谢', '感谢', 'thanks', 'thank you', '多谢']
        query_lower = query.lower().strip()
        return any(t in query_lower for t in thanks)

    def is_goodbye(self, query: str) -> bool:
        """检测是否是告别"""
        goodbyes = ['再见', '拜拜', 'bye', 'goodbye', '下次见']
        query_lower = query.lower().strip()
        return any(g in query_lower for g in goodbyes)

    def get_greeting_response(self, query: str) -> Optional[str]:
        """获取问候语回复"""
        from .prompts import MedicalPrompts

        if self.is_greeting(query):
            return MedicalPrompts.GREETING_RESPONSES.get('你好')
        elif self.is_identity_question(query):
            return MedicalPrompts.GREETING_RESPONSES.get('你是谁')
        elif self.is_thank_you(query):
            return MedicalPrompts.GREETING_RESPONSES.get('谢谢')
        elif self.is_goodbye(query):
            return MedicalPrompts.GREETING_RESPONSES.get('再见')

        return None


# 全局实例
query_classifier = QueryClassifier()