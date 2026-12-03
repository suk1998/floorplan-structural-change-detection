"""Local image ROI picker; no uploaded image leaves the Streamlit app."""
import base64
from pathlib import Path
import cv2
import streamlit.components.v1 as components


_component = components.declare_component("subject_roi", path=str(Path(__file__).parent / "roi_frontend"))


def roi_editor(image, image_id, points=None, *, source_key=""):
    scale = min(1., 1600/max(image.shape[:2]))
    preview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", preview)
    if not ok:
        raise ValueError("ROI 선택 이미지를 만들지 못했습니다.")
    return _component(image="data:image/png;base64,"+base64.b64encode(png).decode("ascii"),
                      image_id=image_id, points=points, default=None, key="subject_roi_"+image_id+"_"+source_key)
