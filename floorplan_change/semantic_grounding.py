"""Extract PDF vector label frames for evidence-bounded semantic grounding."""
import hashlib
from pathlib import Path
from typing import Any

from floorplan_change.contracts import DrawingFrame


def extract_pdf_label_frame_observations(frame: DrawingFrame,
                                         source: str | Path | bytes) -> list[dict[str, Any]]:
    """Return vector rectangle observations in the drawing frame's native coordinates."""
    if frame.source_type != "PDF" or frame.pdf_metadata is None:
        raise ValueError("PDF label frames require a PDF drawing frame.")
    pdf_bytes = source if isinstance(source, bytes) else Path(source).read_bytes()
    if hashlib.sha256(pdf_bytes).hexdigest() != frame.source_sha256:
        raise ValueError("PDF bytes do not match the drawing frame.")

    import pymupdf
    from backend.geometry.space_grounding_geometry import vector_observations

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        if not 0 <= frame.page_index < len(document):
            raise ValueError("PDF page index is outside the source document.")
        page = document[frame.page_index]
        matrix = frame.pdf_metadata.page_to_native.matrix
        rectangles = vector_observations(page, matrix)["rectangles"]

    return [
        {
            "frame_role": frame.role,
            "frame_id": frame.frame_id,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "label_frame_observation_id": rectangle["id"],
            "bbox": [float(value) for value in rectangle["bbox"]],
            "source_path_id": rectangle["path_id"],
            "page_index": frame.page_index,
        }
        for rectangle in rectangles
    ]
