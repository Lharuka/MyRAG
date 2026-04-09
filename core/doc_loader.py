"""
Word 文档加载器
支持 .docx/.doc 文件，包括图片 OCR
"""

from io import BytesIO
from typing import List
from tqdm import tqdm
from PIL import Image
import numpy as np
from docx import Document as DocxDocument
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.document import Document as DocumentType
# ImagePart 导入兼容不同版本
try:
    from docx.image.image import ImagePart
except ImportError:
    from docx.parts.image import ImagePart
from langchain_community.document_loaders import UnstructuredFileLoader

from core.ocr_utils import get_rapid_ocr


class CustomizedOcrDocLoader(UnstructuredFileLoader):
    """
    自定义 Word 文档加载器
    功能：
    1. 提取 Word 中的文本内容
    2. OCR 识别文档中的图片
    3. 提取表格内容
    """

    def _is_paragraph_end(self, text: str) -> bool:
        """判断是否为段落结尾"""
        if not text or not text.strip():
            return False
        return text.strip()[-1] in [".", "。", "？", "?", "!", "！"]

    def _get_elements(self) -> List:
        """提取 Word 元素"""
        
        def doc2text(filepath: str) -> str:
            """将 Word 转换为文本"""
            rapid_ocr = get_rapid_ocr(use_cuda=False)
            doc = DocxDocument(filepath)
            resp = ""
            resp_list = []
            
            def iter_block_items(parent):
                """迭代文档块（段落和表格）"""
                if isinstance(parent, DocumentType):
                    parent_elm = parent.element.body
                elif isinstance(parent, _Cell):
                    parent_elm = parent._tc
                else:
                    raise ValueError("无法解析的文档结构")
                
                for child in parent_elm.iterchildren():
                    if isinstance(child, CT_P):
                        yield Paragraph(child, parent)
                    elif isinstance(child, CT_Tbl):
                        yield Table(child, parent)
            
            # 遍历所有块
            total_blocks = len(doc.paragraphs) + len(doc.tables)
            pbar = tqdm(total=total_blocks, desc="Word 解析进度")
            
            for i, block in enumerate(iter_block_items(doc)):
                pbar.set_description(f"解析块 {i+1}/{total_blocks}")
                pbar.refresh()
                
                if isinstance(block, Paragraph):
                    # 处理段落
                    resp += block.text
                    
                    # 处理段落中的图片
                    images = block._element.xpath('.//pic:pic')
                    for img in images:
                        for img_id in img.xpath('.//a:blip/@r:embed'):
                            part = doc.part.related_parts[img_id]
                            if isinstance(part, ImagePart):
                                image = Image.open(BytesIO(part._blob))
                                
                                # OCR 识别
                                ocr_result, _ = rapid_ocr(np.array(image))
                                if not ocr_result:
                                    continue
                                
                                for line in ocr_result:
                                    text = line[1]
                                    if self._is_paragraph_end(text):
                                        resp_list.append(resp + text)
                                        resp = ""
                                    else:
                                        resp += text.strip()
                
                elif isinstance(block, Table):
                    # 处理表格
                    for row in block.rows:
                        for cell in row.cells:
                            for paragraph in cell.paragraphs:
                                resp += paragraph.text.strip() + "\n"
                
                pbar.update(1)
            
            pbar.close()
            
            if resp:
                resp_list.append(resp)
            
            return "\n".join(resp_list)
        
        text = doc2text(self.file_path)
        # 简单的文本分段，不依赖 unstructured
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        return paragraphs


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python doc_loader.py <docx文件路径>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    print(f"正在解析 Word 文档: {file_path}")
    
    loader = CustomizedOcrDocLoader(file_path=file_path)
    docs = loader.load()
    
    for i, doc in enumerate(docs):
        print(f"\n{'='*60}")
        print(f"文档 {i+1}:")
        print(f"{'='*60}")
        print(doc.page_content[:1000])
        if len(doc.page_content) > 1000:
            print("... (内容已截断)")
