"""Input and requested-region contracts for the existing comparison engine."""
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class CoordinateFrame:
    coordinate_id: str
    frame_id: str
    space_type: Literal["PDF_USER", "PDF_PAGE", "NATIVE", "NORMALIZED", "PROCESSING", "COMPARISON", "DISPLAY"]
    width: float
    height: float
    unit: Literal["PDF_UNIT", "POINT", "PIXEL", "NORMALIZED", "CSS_PIXEL"]
    convention: str

    def __post_init__(self):
        if not self.coordinate_id or not self.frame_id or not self.convention:
            raise ValueError("Coordinate and frame identifiers and convention are required.")
        if self.space_type not in ("PDF_USER", "PDF_PAGE", "NATIVE", "NORMALIZED", "PROCESSING", "COMPARISON", "DISPLAY"):
            raise ValueError("Unknown coordinate space.")
        if self.unit not in ("PDF_UNIT", "POINT", "PIXEL", "NORMALIZED", "CSS_PIXEL"):
            raise ValueError("Unknown coordinate unit.")
        if not all(math.isfinite(v) and v > 0 for v in (self.width, self.height)):
            raise ValueError("Coordinate dimensions must be finite and positive.")


@dataclass(frozen=True)
class CoordinateTransform:
    transform_id: str
    source: CoordinateFrame
    destination: CoordinateFrame
    matrix: np.ndarray | None
    method: str
    status: Literal["VALID", "INVALID"] = "VALID"
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.transform_id or not self.method:
            raise ValueError("Transform identifier and method are required.")
        if not isinstance(self.source, CoordinateFrame) or not isinstance(self.destination, CoordinateFrame):
            raise ValueError("Both transform endpoints must be coordinate frames.")
        if (self.source.coordinate_id == self.destination.coordinate_id and
                self.source != self.destination):
            raise ValueError("A coordinate ID cannot identify different coordinate frames.")
        if self.status == "INVALID":
            if self.matrix is not None or not self.reason_codes:
                raise ValueError("An invalid transform requires a reason and no matrix.")
        elif self.status == "VALID":
            from .coordinates import validate_transform
            matrix = validate_transform(self.matrix)
            object.__setattr__(self, "matrix", np.frombuffer(matrix.tobytes(), np.float64).reshape(3, 3))
        else:
            raise ValueError("Unknown transform status.")

    @property
    def source_coordinate_id(self):
        return self.source.coordinate_id

    @property
    def destination_coordinate_id(self):
        return self.destination.coordinate_id

    def __reduce__(self):
        return (type(self), (self.transform_id, self.source, self.destination, self.matrix,
                            self.method, self.status, self.reason_codes))


@dataclass(frozen=True)
class SpatialLocation:
    coordinate: CoordinateFrame
    location_type: Literal["OBSERVED", "PROJECTED", "UNAVAILABLE"]
    bbox: tuple[float, float, float, float] | None = None
    polygon: tuple[tuple[float, float], ...] | None = None
    transforms: tuple[CoordinateTransform, ...] = ()
    reason_codes: tuple[str, ...] = ()
    support_confirmed: bool = False
    alignment_reliable: bool = False

    def __post_init__(self):
        if not isinstance(self.coordinate, CoordinateFrame):
            raise ValueError("Location requires a coordinate frame.")
        if self.location_type not in ("OBSERVED", "PROJECTED", "UNAVAILABLE"):
            raise ValueError("Unknown location type.")
        if self.location_type == "UNAVAILABLE":
            if self.bbox is not None or self.polygon is not None or not self.reason_codes:
                raise ValueError("Unavailable locations require a reason and no geometry.")
            return
        if self.bbox is None and self.polygon is None:
            raise ValueError("An available location requires geometry.")
        if self.bbox is not None:
            box = np.asarray(self.bbox, dtype=np.float64)
            if box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Location bbox must be finite, nonempty xyxy.")
        if self.polygon is not None:
            points = np.asarray(self.polygon, dtype=np.float64)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
                raise ValueError("Location polygon must contain at least three finite points.")
        if self.location_type == "PROJECTED" and (
                not self.transforms or not self.support_confirmed or not self.alignment_reliable):
            raise ValueError("A projected location requires a valid transform, reliable alignment, and confirmed support.")
        if self.transforms:
            from .coordinates import compose_transforms
            path = compose_transforms(*self.transforms)
            if path.destination != self.coordinate:
                raise ValueError("Transform destination does not match the location coordinate.")

    @property
    def frame_id(self):
        return self.coordinate.frame_id

    @property
    def coordinate_id(self):
        return self.coordinate.coordinate_id

    @property
    def transform_ids(self):
        return tuple(transform.transform_id for transform in self.transforms)


@dataclass(frozen=True)
class PDFMetadata:
    media_box: tuple[float, float, float, float]
    crop_box: tuple[float, float, float, float]
    page_rect: tuple[float, float, float, float]
    page_rotation: int
    pixmap_origin: tuple[int, int]
    pixmap_size: tuple[int, int]
    render_matrix: tuple[tuple[float, ...], ...]
    rotation_matrix: tuple[tuple[float, ...], ...]
    pymupdf_rotation_matrix: tuple[tuple[float, ...], ...]
    pdf_user_to_page: CoordinateTransform
    page_to_native: CoordinateTransform
    native_to_page: CoordinateTransform

    def __post_init__(self):
        user_to_page, page_to_native, native_to_page = (
            self.pdf_user_to_page, self.page_to_native, self.native_to_page)
        if (any(t.status != "VALID" or t.matrix is None for t in (user_to_page, page_to_native, native_to_page)) or
                user_to_page.destination != page_to_native.source or
                native_to_page.source != page_to_native.destination or
                native_to_page.destination != page_to_native.source or
                len({user_to_page.source.frame_id, user_to_page.destination.frame_id,
                     page_to_native.destination.frame_id}) != 1):
            raise ValueError("PDF coordinate transforms are invalid or disconnected.")
        if not np.allclose(native_to_page.matrix @ page_to_native.matrix, np.eye(3), rtol=0., atol=1e-9):
            raise ValueError("PDF native-to-page matrix is not the inverse render transform.")

    def metadata(self):
        def transform(value):
            return {"transform_id": value.transform_id,
                    "source_coordinate_id": value.source_coordinate_id,
                    "destination_coordinate_id": value.destination_coordinate_id,
                    "source_frame_id": value.source.frame_id,
                    "destination_frame_id": value.destination.frame_id,
                    "matrix": value.matrix.tolist(), "method": value.method, "status": value.status}
        def coordinate(value):
            return {"coordinate_id": value.coordinate_id, "frame_id": value.frame_id,
                    "space_type": value.space_type, "width": value.width, "height": value.height,
                    "unit": value.unit, "convention": value.convention}
        return {"media_box": self.media_box, "crop_box": self.crop_box, "page_rect": self.page_rect,
                "page_rotation": self.page_rotation,
                "box_conventions": {"media_box": "PyMuPDF MediaBox", "crop_box": "PyMuPDF CropBox",
                                    "page_rect": "rotated PyMuPDF page rect"},
                "pixmap_origin": self.pixmap_origin, "pixmap_size": self.pixmap_size,
                "render_matrix": self.render_matrix, "rotation_matrix": self.rotation_matrix,
                "pymupdf_rotation_matrix": self.pymupdf_rotation_matrix,
                "coordinate_frames": [coordinate(self.pdf_user_to_page.source),
                                      coordinate(self.pdf_user_to_page.destination),
                                      coordinate(self.page_to_native.destination)],
                "pdf_user_to_page": transform(self.pdf_user_to_page),
                "page_to_native": transform(self.page_to_native),
                "native_to_page": transform(self.native_to_page)}


@dataclass(frozen=True)
class DrawingFrame:
    frame_id: str
    role: Literal["REFERENCE", "TARGET"]
    source_type: Literal["PDF", "IMAGE"]
    source_sha256: str
    page_index: int | None
    width: int
    height: int
    render_scale: float | None
    rotation: float
    image: np.ndarray
    pdf_metadata: PDFMetadata | None = None

    def __post_init__(self):
        if self.pdf_metadata is not None:
            if (self.source_type != "PDF" or
                    self.pdf_metadata.page_to_native.destination != self.native_coordinate or
                    self.pdf_metadata.pixmap_size != (self.width, self.height) or
                    self.pdf_metadata.page_rotation != self.rotation):
                raise ValueError("PDF metadata does not match the drawing frame.")
        image = np.frombuffer(self.image.tobytes(), dtype=self.image.dtype).reshape(self.image.shape)
        object.__setattr__(self, "image", image)

    def __reduce__(self):
        return (type(self), (self.frame_id, self.role, self.source_type, self.source_sha256,
                            self.page_index, self.width, self.height, self.render_scale,
                            self.rotation, self.image, self.pdf_metadata))

    @property
    def native_coordinate(self):
        return CoordinateFrame(self.frame_id + ":native", self.frame_id, "NATIVE",
                               self.width, self.height, "PIXEL", "PIXEL_EDGE")

    def metadata(self):
        return {
            "frame_id": self.frame_id, "role": self.role,
            "source_type": self.source_type, "source_sha256": self.source_sha256,
            "page_index": self.page_index, "width": self.width, "height": self.height,
            "render_scale": self.render_scale, "rotation": self.rotation,
            "native_coordinate_id": self.native_coordinate.coordinate_id,
            "pdf_metadata": self.pdf_metadata.metadata() if self.pdf_metadata else None,
        }


@dataclass(frozen=True)
class ComparisonROI:
    roi_id: str
    frame_id: str
    mode: Literal["MANUAL"]
    polygon: tuple[tuple[float, float], ...]
    mask: np.ndarray
    coordinate_id: str = ""
    polygon_convention: str = "LEGACY_NORMALIZED_ROI"
    polygon_coordinate_id: str = ""

    def __post_init__(self):
        if not self.frame_id:
            raise ValueError("ROI requires a frame ID.")
        expected = self.frame_id + ":native"
        if self.coordinate_id and self.coordinate_id != expected:
            raise ValueError("ROI mask coordinate ID does not match its frame.")
        if not isinstance(self.mask, np.ndarray) or self.mask.ndim != 2:
            raise ValueError("ROI mask must be a two-dimensional array.")
        object.__setattr__(self, "coordinate_id", expected)
        polygon_id = self.frame_id + ":" + self.polygon_convention.lower()
        if self.polygon_coordinate_id and self.polygon_coordinate_id != polygon_id:
            raise ValueError("ROI polygon coordinate ID does not match its frame or convention.")
        object.__setattr__(self, "polygon_coordinate_id", polygon_id)


@dataclass(frozen=True)
class AlignmentResult:
    reference_frame_id: str
    target_frame_id: str
    comparison_coordinate_id: str
    reference_to_target: CoordinateTransform | None
    target_to_reference: CoordinateTransform | None
    selected_method: str
    reliability_source: str
    status: Literal["SUCCESS", "PARTIAL", "FAILED"]
    validation_status: Literal["VERIFIED", "UNVERIFIED", "FAILED"]
    fitting_metrics: dict
    independent_validation_metrics: dict
    requested_mask: np.ndarray
    support_mask: np.ndarray
    reliable_mask: np.ndarray
    comparable_mask: np.ndarray
    uncompared_mask: np.ndarray
    coverage_ratio: float
    aligned_reference: np.ndarray | None
    target_image: np.ndarray
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self):
        if (not self.reference_frame_id or not self.target_frame_id or
                not self.comparison_coordinate_id or not self.selected_method or
                not self.reliability_source):
            raise ValueError("Alignment frame IDs, coordinate ID, method, and reliability source are required.")
        if self.status not in ("SUCCESS", "PARTIAL", "FAILED"):
            raise ValueError("Unknown alignment status.")
        if self.validation_status not in ("VERIFIED", "UNVERIFIED", "FAILED"):
            raise ValueError("Unknown alignment validation status.")
        if not isinstance(self.target_image, np.ndarray) or self.target_image.dtype != np.uint8 or (
                self.target_image.ndim != 3 or self.target_image.shape[2] != 3):
            raise ValueError("Alignment target must be a uint8 BGR image.")

        shape = self.target_image.shape[:2]
        masks = {}
        for name in ("requested_mask", "support_mask", "reliable_mask",
                     "comparable_mask", "uncompared_mask"):
            value = getattr(self, name)
            if not isinstance(value, np.ndarray) or value.dtype != np.bool_ or value.shape != shape:
                raise ValueError(f"{name} must be a boolean mask in Target Native coordinates.")
            masks[name] = value
        requested = masks["requested_mask"]
        comparable = masks["comparable_mask"]
        uncompared = masks["uncompared_mask"]
        if (np.any(comparable & ~requested) or
                np.any(comparable & ~masks["support_mask"]) or
                np.any(comparable & ~masks["reliable_mask"]) or
                np.any(comparable & uncompared) or
                not np.array_equal(comparable | uncompared, requested)):
            raise ValueError("Alignment masks violate the requested/comparable area contract.")
        expected_coverage = (float(np.count_nonzero(comparable)) /
                             float(np.count_nonzero(requested))) if requested.any() else 0.
        if (not math.isfinite(self.coverage_ratio) or
                not math.isclose(self.coverage_ratio, expected_coverage, rel_tol=0., abs_tol=1e-12)):
            raise ValueError("Alignment coverage ratio does not match the masks.")
        for mask in masks.values():
            mask.setflags(write=False)

        if self.status == "FAILED":
            if (self.reference_to_target is not None or self.target_to_reference is not None or
                    self.aligned_reference is not None or comparable.any() or not self.reason_codes):
                raise ValueError("A failed alignment requires reasons and cannot claim a usable transform.")
            return

        forward, inverse = self.reference_to_target, self.target_to_reference
        if (not isinstance(forward, CoordinateTransform) or
                not isinstance(inverse, CoordinateTransform) or
                forward.status != "VALID" or inverse.status != "VALID" or
                forward.source != inverse.destination or
                forward.destination != inverse.source or
                forward.source.frame_id != self.reference_frame_id or
                forward.destination.frame_id != self.target_frame_id or
                forward.destination.coordinate_id != self.comparison_coordinate_id or
                not np.allclose(inverse.matrix @ forward.matrix, np.eye(3), rtol=0., atol=1e-6)):
            raise ValueError("Alignment transforms must be valid, connected inverses.")
        if (forward.destination.space_type != "NATIVE" or
                forward.destination.frame_id != inverse.source.frame_id or
                (forward.destination.height, forward.destination.width) != shape):
            raise ValueError("Alignment comparison coordinates must be Target Native.")
        if (not isinstance(self.aligned_reference, np.ndarray) or
                self.aligned_reference.dtype != np.uint8 or
                self.aligned_reference.shape != self.target_image.shape):
            raise ValueError("Aligned Reference must match the Target BGR image shape.")
        if self.status == "SUCCESS" and not np.array_equal(comparable, requested):
            raise ValueError("SUCCESS requires the complete requested ROI to be comparable.")
        if self.status == "PARTIAL" and (
                not comparable.any() or np.array_equal(comparable, requested)):
            raise ValueError("PARTIAL requires a nonempty strict subset of the requested ROI.")

    @property
    def matrix_r2t(self):
        return self.reference_to_target.matrix if self.reference_to_target is not None else None

    @property
    def matrix_t2r(self):
        return self.target_to_reference.matrix if self.target_to_reference is not None else None

    def metadata(self):
        return {
            "reference_frame_id": self.reference_frame_id,
            "target_frame_id": self.target_frame_id,
            "comparison_coordinate_id": self.comparison_coordinate_id,
            "matrix_r2t": self.matrix_r2t.tolist() if self.matrix_r2t is not None else None,
            "matrix_t2r": self.matrix_t2r.tolist() if self.matrix_t2r is not None else None,
            "selected_method": self.selected_method,
            "reliability_source": self.reliability_source,
            "status": self.status,
            "validation_status": self.validation_status,
            "fitting_metrics": self.fitting_metrics,
            "independent_validation_metrics": self.independent_validation_metrics,
            "coverage_ratio": self.coverage_ratio,
            "reason_codes": list(self.reason_codes),
        }
