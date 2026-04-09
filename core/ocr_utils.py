"""
OCR 工具模块
支持 RapidOCR，自动选择 paddle 或 onnxruntime 版本
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    try:
        from rapidocr_paddle import RapidOCR
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR


def get_rapid_ocr(use_cuda: bool = False) -> "RapidOCR":
    """
    获取 RapidOCR 实例
    
    Args:
        use_cuda: 是否使用 GPU（仅 paddle 版本有效）
    
    Returns:
        RapidOCR 实例
    """
    try:
        from rapidocr_paddle import RapidOCR
        ocr = RapidOCR(
            det_use_cuda=use_cuda,
            cls_use_cuda=use_cuda,
            rec_use_cuda=use_cuda
        )
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
    return ocr
