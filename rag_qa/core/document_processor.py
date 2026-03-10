"""文档处理模块"""
import re
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import hashlib
import sys
sys.path.append('..')
from base.config import config
from base.logger import get_logger

logger = get_logger(__name__)


class DocumentProcessor:
    """文档处理器"""

    def __init__(self):
        self.parent_chunk_size = config.retrieval['parent_chunk_size']
        self.child_chunk_size = config.retrieval['child_chunk_size']
        self.chunk_overlap = config.retrieval['chunk_overlap']

    def process_document(
        self,
        content: str,
        source: str = "medicine",
        doc_id: str = None,
        metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        处理文档，生成父-子切块

        Args:
            content: 文档内容
            source: 来源标识
            doc_id: 文档ID
            metadata: 元数据

        Returns:
            切块列表
        """
        doc_id = doc_id or self._generate_doc_id(content)

        # 检测文档结构
        sections = self._detect_sections(content)

        # 生成父-子切块
        chunks = []

        if sections:
            # 有结构的文档
            chunks = self._chunk_structured_document(sections, doc_id, source, metadata)
        else:
            # 无结构文档
            chunks = self._chunk_plain_document(content, doc_id, source, metadata)

        logger.info(f"文档处理完成: {doc_id}, 生成 {len(chunks)} 个切块")
        return chunks

    def _detect_sections(self, content: str) -> Optional[List[Dict[str, str]]]:
        """
        检测文档结构（药品说明书格式）

        Returns:
            章节列表，每个元素包含 title 和 content
        """
        # 药品说明书常见章节
        section_patterns = [
            r'【药品名称】',
            r'【适应症】',
            r'【用法用量】',
            r'【不良反应】',
            r'【禁忌】',
            r'【注意事项】',
            r'【药物相互作用】',
            r'【药理毒理】',
            r'【药代动力学】',
            r'【贮藏】',
            r'【有效期】',
            r'【批准文号】',
            r'【生产企业】',
        ]

        # 构建匹配模式
        pattern = '(' + '|'.join(section_patterns) + ')'

        # 分割内容
        parts = re.split(pattern, content)

        if len(parts) <= 1:
            return None

        sections = []
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                title = parts[i].strip()
                section_content = parts[i + 1].strip()

                # 清理内容（移除下一个章节标题）
                for p in section_patterns:
                    section_content = section_content.split(p)[0].strip()

                sections.append({
                    'title': title,
                    'content': section_content
                })

        return sections if sections else None

    def _chunk_structured_document(
        self,
        sections: List[Dict[str, str]],
        doc_id: str,
        source: str,
        metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """处理结构化文档"""
        chunks = []

        for section in sections:
            title = section['title']
            content = section['content']

            # 每个章节作为一个父块
            if len(content) <= self.parent_chunk_size:
                # 短章节，直接作为一个块
                chunks.append({
                    'doc_id': doc_id,
                    'parent_id': doc_id,
                    'content': f"{title}\n{content}",
                    'source': source,
                    'section_title': title,
                    'metadata': metadata or {}
                })
            else:
                # 长章节，分割为多个父块
                sub_chunks = self._split_text(content, self.parent_chunk_size)
                for i, sub_chunk in enumerate(sub_chunks):
                    chunks.append({
                        'doc_id': f"{doc_id}_{title}_{i}",
                        'parent_id': doc_id,
                        'content': f"{title}\n{sub_chunk}",
                        'source': source,
                        'section_title': title,
                        'metadata': metadata or {}
                    })

        return chunks

    def _chunk_plain_document(
        self,
        content: str,
        doc_id: str,
        source: str,
        metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """处理无结构文档"""
        chunks = []

        # 分割为父块
        parent_chunks = self._split_text(content, self.parent_chunk_size)

        for i, parent_chunk in enumerate(parent_chunks):
            parent_id = f"{doc_id}_parent_{i}"

            chunks.append({
                'doc_id': parent_id,
                'parent_id': doc_id,
                'content': parent_chunk,
                'source': source,
                'metadata': metadata or {}
            })

            # 生成子块
            child_chunks = self._split_text(parent_chunk, self.child_chunk_size)
            for j, child_chunk in enumerate(child_chunks):
                chunks.append({
                    'doc_id': f"{doc_id}_child_{i}_{j}",
                    'parent_id': parent_id,
                    'content': child_chunk,
                    'source': source,
                    'is_child': True,
                    'metadata': metadata or {}
                })

        return chunks

    def _split_text(self, text: str, chunk_size: int) -> List[str]:
        """
        分割文本

        优先在段落边界分割
        """
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        paragraphs = text.split('\n\n')

        current_chunk = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) + 2 <= chunk_size:
                current_chunk += "\n\n" + para if current_chunk else para
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())

                # 处理超长段落
                if len(para) > chunk_size:
                    sub_chunks = self._split_by_sentences(para, chunk_size)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = para

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _split_by_sentences(self, text: str, chunk_size: int) -> List[str]:
        """按句子分割"""
        sentences = re.split(r'([。！？\n])', text)

        chunks = []
        current_chunk = ""

        i = 0
        while i < len(sentences):
            sentence = sentences[i]
            # 添加标点
            if i + 1 < len(sentences) and sentences[i + 1] in '。！？':
                sentence += sentences[i + 1]
                i += 2
            else:
                i += 1

            if len(current_chunk) + len(sentence) <= chunk_size:
                current_chunk += sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _generate_doc_id(self, content: str) -> str:
        """生成文档ID"""
        return hashlib.md5(content.encode()).hexdigest()[:16]

    def process_file(
        self,
        file_path: str,
        source: str = "medicine",
        metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        处理文件

        Args:
            file_path: 文件路径
            source: 来源标识
            metadata: 元数据

        Returns:
            切块列表
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 根据文件类型处理
        suffix = path.suffix.lower()

        if suffix == '.txt':
            content = path.read_text(encoding='utf-8')
        elif suffix == '.md':
            content = path.read_text(encoding='utf-8')
        elif suffix == '.pdf':
            # PDF处理需要额外的库
            content = self._extract_pdf_content(file_path)
        elif suffix in ['.doc', '.docx']:
            content = self._extract_word_content(file_path)
        else:
            raise ValueError(f"不支持的文件类型: {suffix}")

        doc_id = self._generate_doc_id(content)
        file_metadata = {
            'filename': metadata.get('filename', path.name) if metadata else path.name,
            'file_path': str(path),
            **(metadata or {})
        }

        return self.process_document(content, source, doc_id, file_metadata)

    def _extract_pdf_content(self, file_path: str) -> str:
        """提取PDF内容"""
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(file_path)
            content = ""
            for page in doc:
                content += page.get_text()
            doc.close()
            return content
        except ImportError:
            logger.warning("PyMuPDF未安装，无法处理PDF文件")
            return ""

    def _extract_word_content(self, file_path: str) -> str:
        """提取Word内容"""
        try:
            from docx import Document
            doc = Document(file_path)
            content = "\n".join([para.text for para in doc.paragraphs])
            return content
        except ImportError:
            logger.warning("python-docx未安装，无法处理Word文件")
            return ""


class MedicineDocumentProcessor(DocumentProcessor):
    """药品说明书专用处理器"""

    # 药品说明书字段映射
    FIELD_MAPPING = {
        '药品名称': ['药品名称', '商品名', '通用名'],
        '适应症': ['适应症', '功能主治', '主治'],
        '用法用量': ['用法用量', '剂量', '服用方法'],
        '不良反应': ['不良反应', '副作用'],
        '禁忌': ['禁忌', '禁忌症'],
        '注意事项': ['注意事项', '警示'],
        '药物相互作用': ['药物相互作用', '配伍禁忌'],
    }

    def extract_medicine_info(self, content: str) -> Dict[str, Any]:
        """
        提取药品信息

        Args:
            content: 药品说明书内容

        Returns:
            结构化的药品信息
        """
        info = {}

        for field, aliases in self.FIELD_MAPPING.items():
            pattern = r'【(' + '|'.join(aliases) + r')】\s*([^【]+)'
            match = re.search(pattern, content)
            if match:
                info[field] = match.group(2).strip()

        return info

    def process_document(
        self,
        content: str,
        source: str = "medicine",
        doc_id: str = None,
        metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """处理药品说明书"""
        # 提取药品信息
        medicine_info = self.extract_medicine_info(content)

        # 合并到元数据
        enhanced_metadata = {
            **(metadata or {}),
            'medicine_info': medicine_info
        }

        return super().process_document(content, source, doc_id, enhanced_metadata)


# 全局实例
document_processor = MedicineDocumentProcessor()