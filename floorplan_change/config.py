"""Settings for image comparison, measured in original Target pixels."""
from dataclasses import dataclass
import math
from .roi import validate_polygon


@dataclass(frozen=True)
class Config:
    registration: bool = True
    roi: tuple[float, float, float, float] | None = None
    roi_polygon: tuple[tuple[float, float], ...] | None = None
    registration_validation_threshold_px: float = 3.0
    registration_min_validation_points: int = 8
    registration_validation_min_inlier_ratio: float = .5
    registration_validation_min_spatial_coverage: float = .15
    registration_validation_min_spatial_cells: int = 2
    ink_threshold: int = 210
    color_tolerance: int = 35
    pixel_tolerance: int = 2
    minimum_stroke_width_px: float = 2.2
    min_change_area: int = 12
    grouping_radius: int = 3

    def __post_init__(self):
        if self.roi is not None and self.roi_polygon is not None:
            raise ValueError("사각형 ROI와 다각형 ROI 중 하나만 지정하세요.")
        if self.roi_polygon is not None:
            object.__setattr__(self, "roi_polygon", validate_polygon(self.roi_polygon))
        limits = {"ink_threshold": (1, 255), "color_tolerance": (0, 254),
                  "pixel_tolerance": (0, 10), "min_change_area": (1, 1_000_000),
                  "grouping_radius": (0, 50)}
        for name, (low, high) in limits.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer between {low} and {high}")
        if (isinstance(self.minimum_stroke_width_px, bool) or
                not isinstance(self.minimum_stroke_width_px, (int, float)) or
                not math.isfinite(self.minimum_stroke_width_px) or
                self.minimum_stroke_width_px <= 0):
            raise ValueError("minimum_stroke_width_px must be a positive finite number")
        if self.roi is not None:
            if len(self.roi) != 4 or not all(math.isfinite(x) for x in self.roi):
                raise ValueError("ROI must contain four finite coordinates")
            x1, y1, x2, y2 = self.roi
            if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1:
                raise ValueError("ROI must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
        if (isinstance(self.registration_validation_threshold_px, bool) or
                not isinstance(self.registration_validation_threshold_px, (int, float)) or
                not math.isfinite(self.registration_validation_threshold_px) or
                self.registration_validation_threshold_px <= 0):
            raise ValueError("registration_validation_threshold_px must be a positive finite number")
        if (isinstance(self.registration_min_validation_points, bool) or
                not isinstance(self.registration_min_validation_points, int) or
                self.registration_min_validation_points < 4):
            raise ValueError("registration_min_validation_points must be an integer of at least 4")
        for name in ("registration_validation_min_inlier_ratio",
                     "registration_validation_min_spatial_coverage"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or not 0 < value <= 1):
                raise ValueError(f"{name} must be a finite number in (0, 1]")
        if (isinstance(self.registration_validation_min_spatial_cells, bool) or
                not isinstance(self.registration_validation_min_spatial_cells, int) or
                self.registration_validation_min_spatial_cells < 1):
            raise ValueError("registration_validation_min_spatial_cells must be a positive integer")
