"""
数据库初始化脚本
"""
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from base.config import config
from base.logger import get_logger, setup_logger
from mysql_qa.db.mysql_client import mysql_client
from mysql_qa.cache.redis_client import redis_client
from rag_qa.core.vector_store import vector_store

logger = get_logger(__name__)


def init_mysql():
    """初始化MySQL数据库"""
    logger.info("初始化MySQL数据库...")

    try:
        mysql_client.connect()
        mysql_client.create_tables()
        logger.info("MySQL初始化完成")
        return True
    except Exception as e:
        logger.error(f"MySQL初始化失败: {e}")
        return False


def init_redis():
    """初始化Redis"""
    logger.info("初始化Redis...")

    try:
        redis_client.connect()
        logger.info("Redis初始化完成")
        return True
    except Exception as e:
        logger.error(f"Redis初始化失败: {e}")
        return False


def init_milvus():
    """初始化Milvus向量数据库"""
    logger.info("初始化Milvus向量数据库...")

    try:
        vector_store.connect()
        vector_store.create_collection(drop_if_exists=False)
        vector_store.load_collection()
        logger.info("Milvus初始化完成")
        return True
    except Exception as e:
        logger.error(f"Milvus初始化失败: {e}")
        return False


def insert_sample_qa():
    """插入示例问答数据"""
    logger.info("插入示例问答数据...")

    sample_qa = [
        {
            'question': '阿司匹林的用法用量是什么？',
            'answer': '''阿司匹林的用法用量：

1. 解热镇痛：口服，一次0.3-0.6g，一日3次，必要时每4小时1次。
2. 抗风湿：一日3-5g，分4次口服。
3. 抑制血小板聚集：一日80-300mg，一日1次。

注意事项：
- 宜在饭后服用，以减少对胃的刺激
- 长期服用应定期检查血象
- 孕妇、哺乳期妇女慎用
- 对本品过敏者禁用

请在医生指导下用药。''',
            'category': 'dosage',
            'keywords': '阿司匹林,用法,用量,剂量'
        },
        {
            'question': '布洛芬有什么副作用？',
            'answer': '''布洛芬可能出现的副作用：

1. 消化系统：
   - 恶心、呕吐、胃烧灼感
   - 胃溃疡、消化道出血（长期使用）

2. 神经系统：
   - 头痛、头晕、耳鸣

3. 皮肤：
   - 皮疹、瘙痒

4. 肝肾功能：
   - 长期使用可能影响肝肾功能

5. 心血管：
   - 可能增加心血管事件风险

注意事项：
- 有消化道溃疡史者慎用
- 肝肾功能不全者减量使用
- 孕妇、哺乳期妇女禁用

如出现严重不良反应，请立即就医。''',
            'category': 'side-effect',
            'keywords': '布洛芬,副作用,不良反应'
        },
        {
            'question': '头孢类抗生素过敏怎么办？',
            'answer': '''头孢类抗生素过敏处理：

1. 轻度过敏（皮疹、瘙痒）：
   - 立即停药
   - 口服抗组胺药物（如氯雷他定）
   - 观察症状变化

2. 中度过敏（荨麻疹、血管性水肿）：
   - 立即停药
   - 就医治疗
   - 医生可能给予糖皮质激素

3. 重度过敏（过敏性休克）：
   - 立即停药
   - 拨打120急救电话
   - 保持患者平卧，抬高下肢
   - 如有肾上腺素可立即使用

预防措施：
- 用药前告知医生过敏史
- 必要时进行皮试
- 避免自行用药

重要提示：任何过敏反应都应重视，请及时就医！''',
            'category': 'general',
            'keywords': '头孢,过敏,抗生素,急救'
        },
        {
            'question': '感冒了吃什么药好？',
            'answer': '''普通感冒的用药建议：

1. 对症治疗：
   - 发热头痛：对乙酰氨基酚或布洛芬
   - 鼻塞流涕：盐酸伪麻黄碱或氯雷他定
   - 咳嗽：右美沙芬或氨溴索

2. 复方感冒药：
   - 泰诺（酚麻美敏片）
   - 感康（复方氨酚烷胺片）
   - 白加黑（氨酚伪麻美芬片）

注意事项：
- 不要同时服用多种含对乙酰氨基酚的药物
- 服药期间避免饮酒
- 孕妇、儿童用药需遵医嘱
- 症状持续超过一周应就医

温馨提示：多休息、多喝水，感冒通常一周左右可自愈。''',
            'category': 'general',
            'keywords': '感冒,感冒药,用药建议'
        },
        {
            'question': '高血压患者用药注意事项有哪些？',
            'answer': '''高血压患者用药注意事项：

1. 规律服药：
   - 按时服药，不要自行停药
   - 即使血压正常也要继续服药
   - 不可随意更换药物

2. 常用降压药：
   - 钙通道阻滞剂（如氨氯地平）
   - ACEI/ARB类（如缬沙坦）
   - β受体阻滞剂
   - 利尿剂

3. 生活配合：
   - 低盐饮食（每日盐摄入<5g）
   - 控制体重
   - 适量运动
   - 戒烟限酒

4. 定期监测：
   - 每日测量血压
   - 定期检查心、肾功能
   - 定期复诊

5. 注意药物相互作用：
   - 告知医生正在服用的其他药物
   - 避免与某些感冒药同服

如有不适或血压控制不佳，请及时就医调整用药。''',
            'category': 'guide',
            'keywords': '高血压,降压药,注意事项,用药指导'
        }
    ]

    try:
        count = mysql_client.batch_insert_qa(sample_qa)
        logger.info(f"插入 {count} 条示例问答数据")
        return True
    except Exception as e:
        logger.error(f"插入示例数据失败: {e}")
        return False


def main():
    """主函数"""
    print("=" * 50)
    print("医疗用药智能问答系统 - 数据库初始化")
    print("=" * 50)

    results = {
        'MySQL': init_mysql(),
        'Redis': init_redis(),
        'Milvus': init_milvus()
    }

    # 如果MySQL初始化成功，插入示例数据
    if results['MySQL']:
        results['示例数据'] = insert_sample_qa()

    # 打印结果
    print("\n初始化结果：")
    for name, success in results.items():
        status = "✓ 成功" if success else "✗ 失败"
        print(f"  {name}: {status}")

    # 关闭连接
    try:
        mysql_client.close()
        redis_client.close()
        vector_store.disconnect()
    except:
        pass

    print("\n初始化完成！")

    return all(results.values())


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)