"""
医疗用药智能问答系统 - 启动脚本
"""
import sys
import os

# 在任何其他导入之前禁用 TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# 注释掉强制使用 CPU，允许使用 GPU 加速
# os.environ['CUDA_VISIBLE_DEVICES'] = ''

# 禁用 TensorFlow 导入
sys.modules['tensorflow'] = None

# 确保项目根目录在路径中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

if __name__ == "__main__":
    import argparse
    import uvicorn
    import time

    parser = argparse.ArgumentParser(description='医疗用药智能问答系统')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='服务主机地址')
    parser.add_argument('--port', type=int, default=8000, help='服务端口')
    parser.add_argument('--init', action='store_true', help='初始化数据库')
    parser.add_argument('--reload', action='store_true', help='开发模式（自动重载）')
    parser.add_argument('--no-warmup', action='store_true', help='跳过模型预热')

    args = parser.parse_args()

    if args.init:
        # 初始化数据库
        from init_db import main as init_main
        init_main()
        print("\n数据库初始化完成！")

    # 启动服务
    print(f"\n启动医疗用药智能问答系统...")
    print(f"访问地址: http://{args.host}:{args.port}")
    print(f"API文档: http://{args.host}:{args.port}/docs")

    # 检查是否有 GPU
    try:
        import torch
        if torch.cuda.is_available():
            print(f"检测到 GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("未检测到 GPU，使用 CPU 模式（速度较慢）")
    except:
        print("PyTorch 未安装或无法检测 GPU")

    # 预热模型（在开发模式下跳过，因为会自动重载）
    if not args.no_warmup and not args.reload:
        print("\n预热模型中，请稍候...")
        start = time.time()
        from rag_qa.core.rag_system import rag_system
        rag_system.initialize()
        elapsed = time.time() - start
        print(f"模型预热完成，耗时: {elapsed:.2f}s\n")
    else:
        print("跳过模型预热\n")

    print("按 Ctrl+C 停止服务\n")

    uvicorn.run(
        "app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )