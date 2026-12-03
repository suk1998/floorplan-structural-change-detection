"""Align unchanged content and mark image differences on the original Target."""
from .config import Config
from .contracts import AlignmentResult
from .pipeline import run_pipeline
from .roi_ocr import run_roi_ocr

__all__ = ["AlignmentResult", "Config", "run_pipeline", "run_roi_ocr"]
