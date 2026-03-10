# 医疗用药智能问答系统 (RAG-MedicalAssistant)

基于 RAG（检索增强生成）的医疗用药智能问答系统，支持药品说明书、用药指南的智能问答。

## 功能特性

- **智能问答**: 支持自然语言提问，智能检索相关文档并生成专业回答
- **流式输出**: WebSocket 实时流式响应，用户体验更佳
- **多策略检索**: 支持直接检索、HyDE、子查询等多种检索策略
- **混合检索**: 稠密向量 + 稀疏向量混合检索，准确率更高
- **重排序**: BGE-Reranker 重排序，提升检索质量
- **文档管理**: 支持 PDF/Word/TXT 文档上传、解析、切块、入库
- **知识库管理**: 可视化管理知识库内容
- **多轮对话**: 支持上下文对话，会话历史保存

## 技术架构

- **后端**: FastAPI + WebSocket
- **向量数据库**: Milvus
- **LLM**: 阿里云 DashScope (Qwen)
- **向量模型**: BGE-M3
- **重排序模型**: BGE-Reranker-Large
- **缓存**: Redis
- **数据库**: MySQL 8.0

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/UrsulaDuva/RAG-MedicalAssistant.git
cd RAG-MedicalAssistant
```

### 2. 下载模型

```bash
# 安装依赖
pip install huggingface_hub

# 国内用户设置镜像加速
export HF_ENDPOINT=https://hf-mirror.com

# 下载模型（约3.5GB）
python scripts/download_models.py
```

### 3. 配置 API Key

编辑 `config.ini` 文件，配置阿里云 DashScope API Key：

```ini
[llm]
dashscope_api_key = your_api_key_here
```

> 获取 API Key：https://dashscope.console.aliyun.com/apiKey

### 4. 启动服务

**Docker 方式（推荐）：**

```bash
docker compose up -d
```

**本地开发：**

```bash
pip install -r requirements.txt
python run.py
```

### 5. 访问系统

- 首页：http://localhost:8000
- 智能问答：http://localhost:8000/chat
- 文档上传：http://localhost:8000/static/upload.html
- 知识库：http://localhost:8000/static/knowledge.html
- API 文档：http://localhost:8000/docs

## 项目结构

```
RAG-MedicalAssistant/
├── app.py                  # FastAPI 应用
├── main.py                 # 主逻辑模块
├── run.py                  # 启动脚本
├── config.ini              # 配置文件
├── requirements.txt        # 依赖文件
├── docker-compose.yml      # Docker 编排
├── base/                   # 基础模块
├── rag_qa/                 # RAG 核心
│   ├── core/               # 核心模块
│   └── models/             # 模型文件
├── mysql_qa/               # MySQL BM25 检索
├── static/                 # 前端文件
├── scripts/                # 脚本
└── data/                   # 数据目录
```

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/create_session` | POST | 创建会话 |
| `/api/query` | POST | 非流式查询 |
| `/api/stream` | WebSocket | 流式查询 |
| `/api/history/{session_id}` | GET | 获取历史 |
| `/api/upload` | POST | 上传文档 |
| `/api/stats` | GET | 知识库统计 |
| `/api/documents` | GET | 文档列表 |

## 检索流程

```
用户查询
    ↓
问候语检测 → 返回模板回复
    ↓
意图分类
    ├─ 通用知识 → 直接 LLM 回答
    └─ 专业咨询 → RAG 流程
           ↓
       策略选择 (Direct/HyDE/SubQuery)
           ↓
       Milvus 混合检索
           ↓
       Rerank 重排序
           ↓
       LLM 生成答案（流式输出）
```

## 部署文档

详细部署说明请查看 [部署指南.md](部署指南.md)

## 注意事项

1. **医疗安全**: 系统回答仅供参考，不能替代专业医疗建议
2. **模型要求**: 推荐 16GB+ 内存，GPU 可选
3. **API Key**: 需要配置阿里云 DashScope API Key

## License

MIT License

## GitHub

https://github.com/UrsulaDuva/RAG-MedicalAssistant