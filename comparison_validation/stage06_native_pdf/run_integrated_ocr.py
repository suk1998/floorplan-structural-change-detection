"""Use the already installed local Tesseract via PyMuPDF, without changing it."""

import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_native_pdf.run_native_pdf import memory_peak

OUT = Path(__file__).resolve().parent
TESSDATA = Path(r"C:\Program Files\Tesseract-OCR\tessdata")


def main():
    if not shutil.which("tesseract") or not all((TESSDATA / (lang + ".traineddata")).is_file() for lang in ("kor", "eng")):
        raise RuntimeError("Installed Tesseract executable or kor/eng language data unavailable")
    results = []
    for role, path in (("REFERENCE", REFERENCE_PATH), ("TARGET", TARGET_PATH)):
        start = time.perf_counter()
        try:
            with pymupdf.open(path) as doc:
                page = doc[3]
                textpage = page.get_textpage_ocr(language="kor+eng", dpi=144, full=True,
                                                 tessdata=str(TESSDATA))
                words = page.get_text("words", textpage=textpage)
                results.append({"role": role, "status": "COMPLETED", "page_index": 3,
                                "full": True, "dpi": 144, "language": "kor+eng",
                                "words": [{"bbox_pdf_page": list(w[:4]), "text": w[4],
                                           "block_line_word": list(w[5:])} for w in words],
                                "seconds": time.perf_counter() - start})
        except (RuntimeError, ValueError, OSError) as exc:
            results.append({"role": role, "status": "FAILED", "error": str(exc),
                            "traceback": traceback.format_exc(), "seconds": time.perf_counter() - start})
    result = {"engine": "PyMuPDF get_textpage_ocr, local Tesseract; not a new model",
              "pymupdf_version": pymupdf.VersionBind, "tessdata": str(TESSDATA),
              "peak_working_set_bytes": memory_peak(), "results": results,
              "contribution": "NOT_EVALUATED: OCR text requires separate visual and event validation.",
              "partial_ocr": "NOT_RUN; full OCR alone does not distinguish an added native layer."}
    (OUT / "pymupdf_integrated_ocr.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print([(r["role"], r["status"], len(r.get("words", [])), round(r["seconds"], 2)) for r in results])


if __name__ == "__main__":
    main()
