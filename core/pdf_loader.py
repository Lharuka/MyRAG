"""
PDF 文档加载器
支持文本提取、OCR 识别、表格提取
"""

import re
import cv2
import numpy as np
import pymupdf
from PIL import Image
from typing import List, Iterator
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_community.document_loaders import UnstructuredFileLoader

from core.ocr_utils import get_rapid_ocr

# PDF OCR 控制：只对宽高超过页面一定比例的图片进行 OCR
PDF_OCR_THRESHOLD = (0.6, 0.6)


class CustomizedOcrPdfLoader(UnstructuredFileLoader):
    """
    自定义 PDF 加载器
    功能：
    1. 提取 PDF 中的文本内容
    2. OCR 识别扫描版 PDF 中的图片文字
    3. 识别并转换表格为 Markdown 格式
    4. 智能段落合并
    """
    
    table_enhance: List = None

    def _is_paragraph_end(self, text: str) -> bool:
        """判断是否为段落结尾（中文标点）"""
        if not text or not text.strip():
            return False
        return text.strip()[-1] in [".", "。", "？", "?", "!", "！"]

    def _rotate_img(self, img: np.ndarray, angle: float) -> np.ndarray:
        """旋转图片"""
        h, w = img.shape[:2]
        rotate_center = (w / 2, h / 2)
        M = cv2.getRotationMatrix2D(rotate_center, angle, 1.0)
        new_w = int(h * np.abs(M[0, 1]) + w * np.abs(M[0, 0]))
        new_h = int(h * np.abs(M[0, 0]) + w * np.abs(M[0, 1]))
        M[0, 2] += (new_w - w) / 2
        M[1, 2] += (new_h - h) / 2
        return cv2.warpAffine(img, M, (new_w, new_h))

    def _get_elements(self) -> List:
        """提取 PDF 元素"""
        
        def pdf2text(filepath: str) -> str:
            """将 PDF 转换为文本"""
            rapid_ocr = get_rapid_ocr(use_cuda=False)
            doc = pymupdf.open(filepath)
            resp_list = []
            tab_resp_list = []
            
            # 遍历每一页
            pbar = tqdm(total=doc.page_count, desc="PDF 解析进度")
            for page_num, page in enumerate(doc):
                pbar.set_description(f"解析第 {page_num + 1} 页")
                pbar.refresh()
                
                # 1. 提取文本
                text = page.get_text("text")
                if text:
                    for sub_text in text.split("\n"):
                        if not sub_text.strip() or sub_text.strip().isdigit():
                            continue
                        if self._is_paragraph_end(sub_text):
                            resp_list.append(sub_text)
                        else:
                            resp_list.append(sub_text.strip())
                
                # 2. OCR 识别图片中的文字
                img_list = page.get_image_info(xrefs=True)
                for img in img_list:
                    xref = img.get("xref")
                    if not xref:
                        continue
                    
                    bbox = img["bbox"]
                    # 过滤小图片
                    img_width_ratio = (bbox[2] - bbox[0]) / page.rect.width
                    img_height_ratio = (bbox[3] - bbox[1]) / page.rect.height
                    if (img_width_ratio < PDF_OCR_THRESHOLD[0] or 
                        img_height_ratio < PDF_OCR_THRESHOLD[1]):
                        continue
                    
                    # 提取图片
                    pix = pymupdf.Pixmap(doc, xref)
                    img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                        pix.height, pix.width, -1
                    )
                    
                    # 处理旋转
                    if int(page.rotation) != 0:
                        tmp_img = Image.fromarray(img_array)
                        ori_img = cv2.cvtColor(np.array(tmp_img), cv2.COLOR_RGB2BGR)
                        rot_img = self._rotate_img(ori_img, 360 - page.rotation)
                        img_array = cv2.cvtColor(rot_img, cv2.COLOR_BGR2RGB)
                    
                    # OCR 识别
                    ocr_result, _ = rapid_ocr(img_array)
                    if not ocr_result:
                        continue
                    
                    for line in ocr_result:
                        text = line[1]
                        if text.strip().isdigit():
                            continue
                        if self._is_paragraph_end(text):
                            resp_list.append(text)
                        else:
                            resp_list.append(text.strip())
                
                # 3. 提取表格（text-based）
                tabs = page.find_tables()
                for tab in tabs:
                    header = tab.header
                    table_name = ""
                    if header.external:
                        table_name = "".join(header.names)
                    else:
                        # 尝试从表格上方找表名
                        tab_bbox = pymupdf.Rect(tab.bbox)
                        top_bbox = page.rect
                        top_bbox.y1 = tab_bbox.y0
                        top_text = page.get_text("text", clip=top_bbox)
                        for t in reversed(top_text.split("\n")):
                            if t.strip():
                                table_name = t
                                break
                    
                    # 转换为 Markdown 表格
                    tab_text = tab.to_pandas().to_markdown(index=False)
                    tab_text = re.sub(r'-{2,}', '---', tab_text)
                    tab_text = re.sub(r' {2,}', ' ', tab_text)
                    tab_resp_list.append(f"{table_name}\n{tab_text}")
                
                pbar.update(1)
            
            pbar.close()
            
            # 保存表格增强信息
            if tab_resp_list:
                self.table_enhance = tab_resp_list
            
            return "\n".join(resp_list)
        
        text = pdf2text(self.file_path)
        # 简单的文本分段，不依赖 unstructured
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        return paragraphs

    def lazy_load(self) -> Iterator[Document]:
        """延迟加载 PDF"""
        import copy
        
        elements = self._get_elements()
        if self.mode == "single":
            metadata = self._get_metadata()
            text = "\n\n".join([str(el) for el in elements])
            
            if not self.table_enhance:
                yield Document(page_content=text, metadata=metadata)
            else:
                # 主文档 + 表格文档
                yield Document(page_content=text, metadata=metadata)
                for table in self.table_enhance:
                    yield Document(
                        page_content=table,
                        metadata=copy.deepcopy(metadata)
                    )
        else:
            raise ValueError(f"不支持的 mode: {self.mode}")


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python pdf_loader.py <pdf文件路径>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    print(f"正在解析 PDF: {file_path}")
    
    loader = CustomizedOcrPdfLoader(file_path=file_path)
    docs = loader.load()
    
    for i, doc in enumerate(docs):
        print(f"\n{'='*60}")
        print(f"文档 {i+1}:")
        print(f"{'='*60}")
        print(doc.page_content[:1000])  # 只打印前1000字符
        if len(doc.page_content) > 1000:
            print("... (内容已截断)")
