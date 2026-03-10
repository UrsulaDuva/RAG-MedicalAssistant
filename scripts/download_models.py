#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型下载脚本
下载BGE-M3嵌入模型和BGE-Reranker重排序模型

使用方法:
    python scripts/download_models.py

国内用户可设置镜像加速:
    export HF_ENDPOINT=https://hf-mirror.com
    python scripts/download_models.py
"""

import os
import sys
from pathlib import Path

# 设置HuggingFace镜像（国内用户取消注释）
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 模型保存目录（自动检测本地或Docker环境）
if Path("/app/rag_qa/models").exists():
    MODELS_DIR = Path("/app/rag_qa/models")
else:
    MODELS_DIR = Path(__file__).parent.parent / "rag_qa" / "models"

# 需要下载的模型
REQUIRED_MODELS = {
    "bge-m3": {
        "repo_id": "BAAI/bge-m3",
        "description": "BGE-M3 多语言嵌入模型",
        "size": "约2.2GB",
        "required": True
    },
    "bge-reranker-large": {
        "repo_id": "BAAI/bge-reranker-large",
        "description": "BGE Reranker 重排序模型",
        "size": "约1.3GB",
        "required": True
    }
}


def check_model_exists(model_name: str) -> bool:
    """检查模型是否已存在"""
    model_path = MODELS_DIR / model_name
    if not model_path.exists():
        return False

    # 检查是否有必要的文件
    safetensors_file = model_path / "model.safetensors"
    pytorch_file = model_path / "pytorch_model.bin"
    config_file = model_path / "config.json"

    # 至少需要一个模型文件和配置文件
    has_model = safetensors_file.exists() or pytorch_file.exists()
    has_config = config_file.exists()

    return has_model and has_config


def download_model(model_name: str, repo_id: str) -> bool:
    """下载指定模型"""
    print(f"\n{'='*60}")
    print(f"正在下载: {model_name}")
    print(f"HuggingFace: {repo_id}")
    print(f"{'='*60}")

    try:
        from huggingface_hub import snapshot_download

        target_path = MODELS_DIR / model_name
        target_path.mkdir(parents=True, exist_ok=True)

        print(f"保存路径: {target_path}")
        print("开始下载...")

        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_path),
            local_dir_use_symlinks=False,
            resume_download=True
        )

        print(f"✓ 下载完成: {model_name}")
        return True

    except Exception as e:
        print(f"✗ 下载失败: {e}")
        return False


def check_dependencies():
    """检查依赖"""
    print("\n检查依赖...")

    required = ['huggingface_hub']
    missing = []

    for pkg in required:
        try:
            __import__(pkg)
            print(f"  ✓ {pkg}")
        except ImportError:
            print(f"  ✗ {pkg} (未安装)")
            missing.append(pkg)

    if missing:
        print(f"\n请安装缺失的依赖:")
        print(f"  pip install {' '.join(missing)}")
        return False

    return True


def main():
    """主函数"""
    print("\n" + "="*60)
    print("医疗用药智能问答系统 - 模型下载工具")
    print("="*60)

    # 检查是否跳过下载
    skip_download = os.environ.get("SKIP_MODEL_DOWNLOAD", "false").lower() == "true"
    if skip_download:
        print("\n检测到 SKIP_MODEL_DOWNLOAD=true，跳过模型下载")
        print("请确保模型文件已存在于指定目录")
        return 0

    # 检查依赖
    if not check_dependencies():
        return 1

    # 确保模型目录存在
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n模型保存目录: {MODELS_DIR}")

    # 检测网络
    print("\n检测网络连接...")
    try:
        import socket
        socket.create_connection(("huggingface.co", 443), timeout=5)
        print("✓ 网络连接正常")
    except Exception:
        print("⚠ 无法直接连接 HuggingFace")
        mirror = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
        print(f"使用镜像: {mirror}")
        os.environ["HF_ENDPOINT"] = mirror

    # 下载模型
    success_count = 0
    failed_models = []

    for model_name, model_info in REQUIRED_MODELS.items():
        print(f"\n{'─'*40}")
        print(f"模型: {model_name}")
        print(f"描述: {model_info['description']}")
        print(f"大小: {model_info['size']}")

        if check_model_exists(model_name):
            print("状态: ✓ 已存在，跳过下载")
            success_count += 1
        else:
            print("状态: 需要下载")
            if download_model(model_name, model_info["repo_id"]):
                success_count += 1
            else:
                failed_models.append(model_name)

    # 总结
    print("\n" + "="*60)
    print("下载完成!")
    print(f"成功: {success_count}/{len(REQUIRED_MODELS)}")
    print("="*60)

    if failed_models:
        print(f"\n失败的模型: {', '.join(failed_models)}")
        print("\n手动下载方法:")
        for model_name in failed_models:
            repo_id = REQUIRED_MODELS[model_name]["repo_id"]
            print(f"  1. 访问 https://huggingface.co/{repo_id}")
            print(f"  2. 下载所有文件到: {MODELS_DIR / model_name}")
        return 1

    print("\n✓ 所有模型已就绪!")
    return 0


if __name__ == '__main__':
    sys.exit(main())