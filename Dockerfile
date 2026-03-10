# 医疗用药智能问答系统 - Docker部署配置

# ========== 基础镜像 ==========
FROM python:3.10-slim

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai \
    HF_ENDPOINT=https://hf-mirror.com

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 复制项目文件
COPY . .

# 创建必要目录
RUN mkdir -p /app/data/medicine_data /app/logs /app/rag_qa/models

# 设置模型下载脚本权限
RUN chmod +x /app/scripts/download_models.py

# 创建启动脚本
RUN echo '#!/bin/bash\n\
echo "=========================================="\n\
echo "医疗用药智能问答系统启动中..."\n\
echo "==========================================";\n\
\n\
# 检查并下载模型\n\
if [ "$SKIP_MODEL_DOWNLOAD" != "true" ]; then\n\
    echo "检查模型文件...";\n\
    python /app/scripts/download_models.py || echo "模型下载失败，请手动下载";\n\
fi\n\
\n\
# 启动应用\n\
echo "启动应用服务...";\n\
exec python run.py\n\
' > /app/start.sh && chmod +x /app/start.sh

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/api/stats || exit 1

# 启动命令
CMD ["/bin/bash", "/app/start.sh"]