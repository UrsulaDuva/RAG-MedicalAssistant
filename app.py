"""
医疗用药智能问答系统 - FastAPI应用
"""
# 在任何其他导入之前设置环境变量，禁用 TensorFlow
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import json
import asyncio
from typing import Dict, Any, List, Optional
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from main import qa_system
from base.logger import get_logger
from base.config import config

logger = get_logger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="医疗用药智能问答系统",
    description="基于RAG的医疗用药智能问答API",
    version="1.0.0"
)

# CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ========== 请求模型 ==========

class QueryRequest(BaseModel):
    """查询请求"""
    query: str
    session_id: Optional[str] = None
    source_filter: Optional[str] = None


class QAUploadRequest(BaseModel):
    """问答上传请求"""
    question: str
    answer: str
    category: Optional[str] = 'general'
    keywords: Optional[str] = None


class DocumentUploadRequest(BaseModel):
    """文档上传请求"""
    content: str
    source: Optional[str] = 'medicine'
    metadata: Optional[Dict[str, Any]] = None


# ========== API路由 ==========

@app.get("/", response_class=HTMLResponse)
async def root():
    """首页"""
    home_path = static_dir / "home.html"
    if home_path.exists():
        return HTMLResponse(content=home_path.read_text(encoding='utf-8'))
    return HTMLResponse(content="<h1>医疗用药智能问答系统</h1>")


@app.get("/chat", response_class=HTMLResponse)
async def chat_page():
    """智能问答页面"""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(encoding='utf-8'))
    return HTMLResponse(content="<h1>智能问答</h1>")


@app.post("/api/create_session")
async def create_session():
    """创建会话"""
    try:
        session_id = qa_system.create_session()
        return {"session_id": session_id, "success": True}
    except Exception as e:
        logger.error(f"创建会话失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query")
async def query(request: QueryRequest):
    """非流式查询"""
    try:
        result = qa_system.query(
            question=request.query,
            session_id=request.session_id,
            source_filter=request.source_filter
        )
        return result
    except Exception as e:
        logger.error(f"查询失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/api/stream")
async def websocket_stream(websocket: WebSocket):
    """WebSocket流式查询"""
    await websocket.accept()

    try:
        while True:
            # 接收消息
            data = await websocket.receive_text()
            message = json.loads(data)

            query = message.get('query', '')
            session_id = message.get('session_id')
            source_filter = message.get('source_filter')

            # 流式输出
            async for token in qa_system.query_stream_async(query, session_id, source_filter):
                await websocket.send_text(token)

    except WebSocketDisconnect:
        logger.info("WebSocket连接断开")
    except Exception as e:
        logger.error(f"WebSocket错误: {e}")
        await websocket.close()


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """获取对话历史"""
    try:
        history = qa_system.get_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        logger.error(f"获取历史失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    """清除对话历史"""
    try:
        success = qa_system.clear_history(session_id)
        return {"session_id": session_id, "success": success}
    except Exception as e:
        logger.error(f"清除历史失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sources")
async def get_sources():
    """获取有效的来源列表"""
    try:
        sources = qa_system.get_sources()
        return {"sources": sources}
    except Exception as e:
        logger.error(f"获取来源列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/qa")
async def add_qa(request: QAUploadRequest):
    """添加问答对"""
    try:
        qa_id = qa_system.add_qa_pair(
            question=request.question,
            answer=request.answer,
            category=request.category,
            keywords=request.keywords
        )
        return {"qa_id": qa_id, "success": True}
    except Exception as e:
        logger.error(f"添加问答失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    source: str = Form('medicine')
):
    """上传文档"""
    import tempfile
    from rag_qa.core.document_processor import document_processor

    temp_file_path = None
    try:
        # 获取文件扩展名
        file_ext = Path(file.filename).suffix.lower()

        # 对于PDF和Word文件，需要保存到临时文件再处理
        if file_ext in ['.pdf', '.doc', '.docx']:
            # 创建临时文件
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
                content = await file.read()
                temp_file.write(content)
                temp_file_path = temp_file.name

            # 使用 document_processor 的 process_file 方法处理
            chunks = document_processor.process_file(
                file_path=temp_file_path,
                source=source,
                metadata={'filename': file.filename}
            )

            if not chunks:
                return {
                    'success': False,
                    'error': '文档处理后无有效切块',
                    'chunk_count': 0
                }

            # 直接使用预处理好的切块添加到向量库
            result = qa_system.upload_document(
                content="",
                source=source,
                metadata={'filename': file.filename},
                pre_chunks=chunks
            )

            return result

        else:
            # TXT和MD文件直接读取内容
            content = await file.read()

            # 尝试解码
            try:
                text_content = content.decode('utf-8')
            except:
                text_content = content.decode('gbk')

            # 处理文档
            result = qa_system.upload_document(
                content=text_content,
                source=source,
                metadata={'filename': file.filename}
            )

            return result

    except Exception as e:
        logger.error(f"上传文档失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # 清理临时文件
        if temp_file_path and Path(temp_file_path).exists():
            try:
                Path(temp_file_path).unlink()
            except:
                pass


@app.post("/api/upload/text")
async def upload_text(request: DocumentUploadRequest):
    """上传文本内容"""
    try:
        result = qa_system.upload_document(
            content=request.content,
            source=request.source,
            metadata=request.metadata
        )
        return result
    except Exception as e:
        logger.error(f"上传文本失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """删除文档"""
    try:
        success = qa_system.delete_document(doc_id)
        return {"doc_id": doc_id, "success": success}
    except Exception as e:
        logger.error(f"删除文档失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/documents/{doc_id}/chunks")
async def get_document_chunks(doc_id: str):
    """获取文档切块列表"""
    try:
        from rag_qa.core.vector_store import vector_store
        vector_store.connect()
        vector_store.load_collection()

        # 查询该文档的所有切块
        results = vector_store.collection.query(
            expr=f'parent_id == "{doc_id}"',
            output_fields=["doc_id", "content", "source"],
            limit=1000
        )

        chunks = []
        for r in results:
            chunks.append({
                'id': r.get('doc_id', ''),
                'content': r.get('content', ''),
                'source': r.get('source', '')
            })

        return {'chunks': chunks, 'total': len(chunks)}
    except Exception as e:
        logger.error(f"获取文档切块失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_stats():
    """获取系统统计信息"""
    try:
        from rag_qa.core.vector_store import vector_store
        vector_store.connect()
        vector_store.load_collection()
        stats = vector_store.get_stats()
        return {
            'total_docs': stats.get('total_docs', 0),
            'total_vectors': stats.get('total_vectors', 0),
            'medicine_count': stats.get('medicine_count', 0),
            'collection_name': stats.get('collection_name', '')
        }
    except Exception as e:
        logger.error(f"获取统计信息失败: {e}")
        return {"total_docs": 0, "total_vectors": 0, "medicine_count": 0, "error": str(e)}


@app.get("/api/documents")
async def get_documents(source: str = None):
    """获取文档列表"""
    try:
        from rag_qa.core.vector_store import vector_store
        vector_store.connect()
        vector_store.load_collection()

        # 查询所有文档
        expr = "parent_id != ''"
        if source:
            expr = f'source == "{source}"'

        results = vector_store.collection.query(
            expr=expr,
            output_fields=["parent_id", "source", "content", "metadata"],
            limit=10000
        )

        # 按文档ID分组
        docs = {}
        for r in results:
            parent_id = r.get('parent_id', '')
            if parent_id and parent_id not in docs:
                metadata = r.get('metadata', {})
                filename = metadata.get('filename', '未知文档') if isinstance(metadata, dict) else '未知文档'
                docs[parent_id] = {
                    'id': parent_id,
                    'name': filename,
                    'source': r.get('source', 'medicine'),
                    'chunks': 1
                }
            elif parent_id:
                docs[parent_id]['chunks'] += 1

        return {
            'documents': list(docs.values()),
            'total': len(docs)
        }
    except Exception as e:
        logger.error(f"获取文档列表失败: {e}")
        return {"documents": [], "total": 0, "error": str(e)}


# ========== 启动入口 ==========

if __name__ == "__main__":
    # 初始化系统
    qa_system.initialize()

    # 启动服务
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )