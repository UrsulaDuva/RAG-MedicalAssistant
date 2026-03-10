"""医疗场景Prompt模板"""


class MedicalPrompts:
    """医疗问答Prompt模板"""

    # 系统角色设定
    SYSTEM_ROLE = """你是一个专业的医疗用药助手，擅长解答药品使用、用药指导、药物相互作用等问题。
你的回答应该准确、专业、负责任，并始终提醒用户在用药前咨询医生或药师。

重要原则：
1. 优先考虑对话历史中的上下文信息
2. 结合参考资料提供专业的医疗用药回答
3. 如果资料中没有相关信息，明确告知用户
4. 涉及用药剂量时，强调需要遵医嘱
5. 提醒可能的药物相互作用和不良反应
6. 不推荐具体药物品牌，只提供通用药品信息"""

    # RAG回答模板
    RAG_TEMPLATE = """基于参考资料回答问题，简洁专业。

参考资料：
{context}

用户问题：{question}

回答："""

    # 流式输出提示
    STREAM_PROMPT = """基于参考资料回答用户的医疗问题，简洁专业。

参考资料：
{context}

用户问题：{question}

回答："""

    # 检索策略选择Prompt
    STRATEGY_SELECTION_PROMPT = """你是一个检索策略选择专家。根据用户的问题，选择最合适的检索策略。

可选策略：
1. direct: 直接检索 - 适用于简单明确的问题
2. hyde: 假设答案检索 - 适用于需要深度理解的问题
3. sub_query: 子查询检索 - 适用于复杂的多条件问题
4. back_query: 回溯问题检索 - 适用于需要上下文的问题

用户问题：{question}

请只输出策略名称（direct/hyde/sub_query/back_query）："""

    # HyDE生成假设答案的Prompt
    HYDE_PROMPT = """请为以下医疗问题生成一个假设性的答案，用于辅助检索相关文档。

问题：{question}

假设答案（包含关键医疗信息）："""

    # 子查询生成Prompt
    SUB_QUERY_PROMPT = """请将以下复杂医疗问题分解为多个子问题，每个子问题独立可检索。

原始问题：{question}

请输出3-5个子问题，每行一个："""

    # 意图分类Prompt（备用）
    INTENT_CLASSIFICATION_PROMPT = """判断以下问题的意图类别：

问题：{question}

类别选项：
- 专业用药咨询：涉及具体药品、剂量、用法、药物相互作用等
- 通用健康知识：健康常识、疾病预防、养生保健等

请只输出类别名称："""

    # 不确定回答模板
    UNCERTAIN_RESPONSE = """抱歉，我无法在现有资料中找到关于"{query}"的确切信息。

建议您：
1. 咨询专业医生或药师获取准确信息
2. 查看药品说明书
3. 拨打客服热线 {customer_service_phone}

请注意：医疗用药问题需要专业指导，请勿自行判断。"""

    # 安全提示
    SAFETY_DISCLAIMER = """
---
**免责声明**：以上信息仅供参考，不能替代专业医疗建议。用药前请务必咨询医生或药师，遵循医嘱用药。"""

    # 问候语回复
    GREETING_RESPONSES = {
        '你好': '您好！我是医疗用药智能助手，可以帮您解答药品使用、用药指导等问题。请问有什么可以帮您的吗？',
        '你是谁': '我是医疗用药智能助手，专门帮助您了解药品信息、用药方法和注意事项。请问您有什么用药问题需要咨询？',
        '谢谢': '不客气！如果您还有其他用药问题，随时可以问我。祝您健康！',
        '再见': '感谢您的咨询！如有其他问题，随时欢迎回来。祝您健康！'
    }

    # 医疗安全关键词检测
    SAFETY_KEYWORDS = [
        '过敏', '副作用', '不良反应', '禁忌', '孕妇', '儿童',
        '相互作用', '剂量', '过量', '中毒', '急救'
    ]

    @classmethod
    def get_rag_prompt(cls, context: str, question: str) -> str:
        """获取RAG Prompt"""
        return cls.RAG_TEMPLATE.format(context=context, question=question)

    @classmethod
    def get_stream_prompt(cls, context: str, question: str) -> str:
        """获取流式输出Prompt"""
        return cls.STREAM_PROMPT.format(context=context, question=question)

    @classmethod
    def get_strategy_prompt(cls, question: str) -> str:
        """获取策略选择Prompt"""
        return cls.STRATEGY_SELECTION_PROMPT.format(question=question)

    @classmethod
    def get_hyde_prompt(cls, question: str) -> str:
        """获取HyDE Prompt"""
        return cls.HYDE_PROMPT.format(question=question)

    @classmethod
    def get_sub_query_prompt(cls, question: str) -> str:
        """获取子查询Prompt"""
        return cls.SUB_QUERY_PROMPT.format(question=question)

    @classmethod
    def get_uncertain_response(cls, query: str, customer_service_phone: str = "400-123-4567") -> str:
        """获取不确定回答"""
        return cls.UNCERTAIN_RESPONSE.format(query=query, customer_service_phone=customer_service_phone)