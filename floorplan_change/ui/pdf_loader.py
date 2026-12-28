from pathlib import Path
from floorplan_change.performance import measured,stage

import hashlib
import json
from typing import Literal
import fitz
import cv2
import numpy as np

from ..contracts import CoordinateFrame, CoordinateTransform, DrawingFrame, PDFMetadata
from ..coordinates import invert_transform


def _open_pdf(data):
    try:
        return fitz.open(stream=data, filetype="pdf")
    except fitz.FileDataError as exc:
        raise ValueError("PDF를 읽을 수 없습니다. 파일이 비어 있거나 손상되었습니다.") from exc


def sample_sources(directory):
    source_directory = Path(directory) / "source_drawings"
    paths = [source_directory / name for name in ("자이사업승인도서.pdf", "자이실시도서.pdf")]
    return [(path.name, path.read_bytes()) for path in paths]


def pdf_count(data):
    with _open_pdf(data) as doc:
        if doc.needs_pass:
            raise ValueError("암호가 설정된 PDF는 지원하지 않습니다.")
        return len(doc)


def _matrix(value):
    a, b, c, d, e, f = value
    return np.array([[a, c, e], [b, d, f], [0., 0., 1.]], dtype=np.float64)


def _page_to_native(render_matrix, rotation_matrix, pixmap_origin):
    x, y = pixmap_origin
    origin = np.array([[1., 0., -x], [0., 1., -y], [0., 0., 1.]])
    return origin @ render_matrix @ rotation_matrix


def _effective_page_rotation(matrix, page_size, rotated_rect):
    width, height = page_size
    corners = np.array([[0., 0.], [width, 0.], [width, height], [0., height]])
    rotated = corners @ matrix[:2, :2].T + matrix[:2, 2]
    actual_size = np.ptp(rotated, axis=0)
    expected_size = np.array([rotated_rect[2] - rotated_rect[0], rotated_rect[3] - rotated_rect[1]])
    if not np.allclose(actual_size, expected_size, atol=1e-4, rtol=1e-6):
        raise ValueError("PDF 페이지 회전과 실제 페이지 크기가 일치하지 않습니다.")
    effective = matrix.copy()
    effective[:2, 2] += np.array(rotated_rect[:2]) - rotated.min(axis=0)
    return effective


@measured('pdf_render')
def _render_pdf(data, page, zoom):
    if not .5 <= zoom <= 4:
        raise ValueError("PDF 배율은 0.5~4여야 합니다.")
    with _open_pdf(data) as doc:
        if doc.needs_pass:
            raise ValueError("암호가 설정된 PDF는 지원하지 않습니다.")
        if not 1 <= page <= len(doc):
            raise ValueError(f"페이지는 1~{len(doc)} 범위여야 합니다.")
        selected = doc[page-1]
        if selected.rect.width * selected.rect.height * zoom**2 > 40_000_000:
            raise ValueError("페이지가 너무 큽니다. PDF 배율을 줄여주세요.")
        rotation = selected.rotation
        pymupdf_rotation = _matrix(selected.rotation_matrix)
        page_rect = tuple(selected.rect)
        media_box, crop_box = tuple(selected.mediabox), tuple(selected.cropbox)
        # PyMuPDF exposes a crop-relative transformation for rotated pages;
        # obtain PDF_USER -> unrotated PDF_PAGE before restoring the rotation.
        if rotation:
            selected.set_rotation(0)
        user_to_page = _matrix(selected.transformation_matrix)
        page_width, page_height = selected.rect.width, selected.rect.height
        rotation_matrix = _effective_page_rotation(pymupdf_rotation, (page_width, page_height), page_rect)
        if rotation:
            selected.set_rotation(rotation)
        render = fitz.Matrix(zoom, zoom)
        pix = selected.get_pixmap(matrix=render, colorspace=fitz.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        info = {"media_box": media_box, "crop_box": crop_box, "page_rect": page_rect,
                "page_rotation": rotation, "pixmap_origin": (pix.x, pix.y),
                "pixmap_size": (pix.width, pix.height), "render_matrix": _matrix(render),
                "rotation_matrix": rotation_matrix, "pymupdf_rotation_matrix": pymupdf_rotation,
                "user_to_page": user_to_page,
                "page_to_native": _page_to_native(_matrix(render), rotation_matrix, (pix.x, pix.y)),
                "page_size": (page_width, page_height)}
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), info


def pdf_page(data, page=1, zoom=2.):
    return _render_pdf(data, page, zoom)[0]


def load_image(path, page=1, zoom=2.):
    path = Path(path)
    return load_bytes(path.read_bytes(), path.name, page, zoom)


def load_bytes(data, name, page=1, zoom=2.):
    if Path(name).suffix.lower() == ".pdf":
        return pdf_page(data, page, zoom)
    if not data:
        raise ValueError(f"이미지 파일이 비어 있습니다: {name}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {name}")
    if image.shape[0] * image.shape[1] > 40_000_000:
        raise ValueError("이미지가 너무 큽니다. 4천만 픽셀 이하로 줄여주세요.")
    return image


def load_frame_bytes(data, name, role: Literal["REFERENCE", "TARGET"], page=1, zoom=2.):
    """Decode a source into a native BGR frame; external page numbers are 1-based."""
    if role not in ("REFERENCE", "TARGET"):
        raise ValueError("프레임 역할은 REFERENCE 또는 TARGET이어야 합니다.")
    is_pdf = Path(name).suffix.lower() == ".pdf"
    if is_pdf:
        image, pdf_info = _render_pdf(data, page, zoom)
        rotation = float(pdf_info["page_rotation"])
    else:
        image = load_bytes(data, name, page, zoom)
        pdf_info = None
        rotation = 0.
    source_hash = hashlib.sha256(data).hexdigest()
    identity = {
        "source_sha256": source_hash, "role": role,
        "source_type": "PDF" if is_pdf else "IMAGE",
        "page_index": page-1 if is_pdf else None,
        "render_scale": float(zoom) if is_pdf else None,
        "rotation": rotation, "width": image.shape[1], "height": image.shape[0],
    }
    frame_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    if pdf_info is not None:
        native = CoordinateFrame(frame_id + ":native", frame_id, "NATIVE",
                                 image.shape[1], image.shape[0], "PIXEL", "PIXEL_EDGE")
        page_coordinate = CoordinateFrame(frame_id + ":pdf_page", frame_id, "PDF_PAGE",
                                           *pdf_info["page_size"], "POINT", "PYMUPDF_UNROTATED_PAGE")
        media_box = pdf_info["media_box"]
        user_coordinate = CoordinateFrame(frame_id + ":pdf_user", frame_id, "PDF_USER",
                                           media_box[2] - media_box[0], media_box[3] - media_box[1],
                                           "PDF_UNIT", "PDF_USER_SPACE")
        user_to_page = CoordinateTransform(frame_id + ":user_to_page", user_coordinate, page_coordinate,
                                           pdf_info["user_to_page"], "pymupdf_transformation_matrix")
        page_to_native = CoordinateTransform(frame_id + ":page_to_native", page_coordinate, native,
                                             pdf_info["page_to_native"], "pymupdf_render")
        pdf_metadata = PDFMetadata(
            media_box, pdf_info["crop_box"], pdf_info["page_rect"], pdf_info["page_rotation"],
            pdf_info["pixmap_origin"], pdf_info["pixmap_size"],
            tuple(map(tuple, pdf_info["render_matrix"].tolist())),
            tuple(map(tuple, pdf_info["rotation_matrix"].tolist())),
            tuple(map(tuple, pdf_info["pymupdf_rotation_matrix"].tolist())),
            user_to_page, page_to_native, invert_transform(page_to_native))
    else:
        pdf_metadata = None
    return DrawingFrame(frame_id=frame_id, image=image, pdf_metadata=pdf_metadata, **identity)


def load_frame(path, role: Literal["REFERENCE", "TARGET"], page=1, zoom=2.):
    path = Path(path)
    return load_frame_bytes(path.read_bytes(), path.name, role, page, zoom)
