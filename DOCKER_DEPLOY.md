# 医疗用药智能问答系统 - Docker 部署文档

## 快速开始

### 1. 环境准备

确保已安装以下软件：
- Docker (20.10+)
- Docker Compose (v2.0+)

```bash
# 检查 Docker 版本
docker --version
docker compose version
```

### 2. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入必要的配置
# 主要需要配置 DASHSCOPE_API_KEY
vim .env
```

**必须配置的项目：**
- `DASHSCOPE_API_KEY`: 阿里云 DashScope API Key（从 https://dashscope.console.aliyun.com/apiKey 获取）

### 3. 启动服务

```bash
# 构建并启动所有服务（首次启动需要下载镜像和模型，约需15-30分钟）
docker compose up -d

# 查看服务状态
docker compose ps

# 查看日志
docker compose logs -f app
```

### 4. 访问系统

- **主页**: http://localhost:8000
- **智能问答**: http://localhost:8000/chat
- **文档上传**: http://localhost:8000/static/upload.html
- **知识库**: http://localhost:8000/static/knowledge.html

## 服务说明

| 服务 | 端口 | 说明 |
|------|------|------|
| App | 8000 | 主应用服务 |
| MySQL | 3306 | 关系型数据库 |
| Redis | 6379 | 缓存服务 |
| Milvus | 19530 | 向量数据库 |
| MinIO | 9000/9001 | 对象存储 |

## 常用命令

```bash
# 启动服务
docker compose up -d

# 停止服务
docker compose down

# 重启服务
docker compose restart

# 查看日志
docker compose logs -f [service_name]

# 进入容器
docker exec -it medical_app bash

# 重新构建应用
docker compose build app --no-cache
docker compose up -d app
```

## 数据持久化

所有数据存储在 Docker volumes 中：
- `mysql_data`: MySQL 数据
- `redis_data`: Redis 数据
- `milvus_data`: Milvus 向量数据
- `models_data`: 模型文件

## 模型管理

### 自动下载
首次启动时会自动下载所需模型（BGE-M3、BGE-reranker-large等）。

### 手动下载
如果网络受限，可以手动下载模型：

```bash
# 进入容器
docker exec -it medical_app bash

# 手动运行下载脚本
python /app/scripts/download_models.py
```

### 使用已有模型
将模型文件挂载到容器中：

```yaml
# 在 docker-compose.yml 中添加
volumes:
  - ./models:/app/rag_qa/models
```

并设置环境变量：
```
SKIP_MODEL_DOWNLOAD=true
```

## 离线部署

1. 在有网络的机器上构建镜像：
```bash
docker compose build
docker save -o medical_qa_images.tar \
  medical_qa_system-app:latest \
  mysql:8.0 \
  redis:7-alpine \
  milvusdb/milvus:v2.3.3 \
  quay.io/coreos/etcd:v3.5.5 \
  minio/minio:RELEASE.2023-03-20T20-16-18Z
```

2. 传输文件到目标机器
3. 加载镜像：
```bash
docker load -i medical_qa_images.tar
```

4. 配置并启动服务

## 故障排查

### 服务无法启动
```bash
# 检查日志
docker compose logs app

# 检查依赖服务状态
docker compose ps
```

### 模型下载失败
```bash
# 使用国内镜像
export HF_ENDPOINT=https://hf-mirror.com
docker compose up -d
```

### 数据库连接失败
```bash
# 检查 MySQL 状态
docker compose logs mysql

# 重启 MySQL
docker compose restart mysql
```

## 安全建议

1. **修改默认密码**：在生产环境中修改 `.env` 中的所有默认密码
2. **限制端口访问**：仅开放必要端口（8000），其他服务端口不应暴露到公网
3. **使用 HTTPS**：建议配置反向代理（如 Nginx）并启用 SSL
4. **定期备份**：定期备份 MySQL 数据和 Milvus 向量数据