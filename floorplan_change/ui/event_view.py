"""Customer numbering, raster fallback, native-frame rendering and CSV export."""
import json
import math
from dataclasses import asdict, is_dataclass

import cv2
from floorplan_change.comparison_report import csv_bytes
from floorplan_change.contracts import CoordinateFrame, CoordinateTransform
from floorplan_change.coordinates import transform_bbox


COLUMNS = ["번호", "Event ID", "Reference 페이지", "Target 페이지", "변경 유형", "검증 상태",
           "설명", "이전 판독", "이후 판독", "객체", "공간", "Reference geometry",
           "Target geometry", "사유", "Evidence IDs"]


def raster_customer_events(result, reference, target):
    """Represent existing raster regions as unverified display candidates."""
    events, interpretations = [], []
    transform = result["alignment_result"].target_to_reference
    source, destination = target.native_coordinate, reference.native_coordinate
    if transform is not None and not isinstance(transform, CoordinateTransform):
        # Streamlit may reload the class while a prior result remains in session state.
        if (type(transform).__module__ != CoordinateTransform.__module__ or
                type(transform).__name__ != CoordinateTransform.__name__ or
                not is_dataclass(transform.source) or not is_dataclass(transform.destination) or
                asdict(transform.source) != asdict(source) or asdict(transform.destination) != asdict(destination)):
            raise ValueError("Stored transform does not match the current coordinate frames.")
        source = CoordinateFrame(**asdict(source))
        destination = CoordinateFrame(**asdict(destination))
        transform = CoordinateTransform(transform.transform_id, source, destination, transform.matrix,
                                        transform.method, transform.status, transform.reason_codes)
    unverified = result["alignment_result"].validation_status != "VERIFIED"
    alignment_reasons = ["UNVERIFIED_ALIGNMENT"] if unverified else []
    for change in result["changes"]:
        event_id = "raster:" + change["change_id"]
        projected = (transform_bbox(change["bbox"], transform,
                                    source=source, destination=destination,
                                    clip_size=(reference.width, reference.height)).clipped_bbox
                     if transform is not None else None)
        reference_geometry = {
            "frame_id": reference.frame_id, "coordinate_id": reference.native_coordinate.coordinate_id,
            "bbox": projected, "status": "PROJECTED" if projected else "UNAVAILABLE",
            "reason_codes": alignment_reasons + ([] if projected else ["LOCATION_UNAVAILABLE"]),
        }
        target_geometry = {
            "frame_id": target.frame_id, "coordinate_id": target.native_coordinate.coordinate_id,
            "bbox": change["bbox"], "status": "OBSERVED", "reason_codes": [],
        }
        events.append({"event_id": event_id, "source_evidence_ids": [],
                       "change_type": "RASTER_DIFFERENCE", "verification_status": "REVIEW",
                       "verification_reason_codes": ["RASTER_ONLY"] + alignment_reasons,
                       "reference_geometry": [reference_geometry], "target_geometry": [target_geometry]})
        if change["added_pixels"] and change["removed_pixels"]:
            detail = "추가와 삭제로 보이는 차이"
        elif change["added_pixels"]:
            detail = "추가로 보이는 차이"
        else:
            detail = "삭제로 보이는 차이"
        subject = "정합과 실제 변경 여부" if unverified else "실제 변경 여부"
        interpretations.append({"event_id": event_id,
                                "description_ko": f"도면 {change['location']}에서 {detail}가 감지되었습니다. "
                                                  f"{subject}는 확인이 필요합니다.",
                                "customer_description_ko": f"도면 {change['location']}에서 {detail}가 감지되었습니다. "
                                                           f"{subject}는 확인이 필요합니다."})
    return events, interpretations


def customer_rows(events, interpretations, pages):
    semantics = {item["event_id"]: item for item in interpretations}
    rows = []
    for event in events:
        if event["verification_status"] == "EXCLUDED":
            continue
        semantic = semantics.get(event["event_id"], {})
        row = {
            "번호": len(rows) + 1, "Event ID": event["event_id"],
            "Reference 페이지": pages[0], "Target 페이지": pages[1],
            "변경 유형": event["change_type"], "검증 상태": event["verification_status"],
            "설명": semantic.get("description_ko",
                                 "해당 영역은 비교할 수 없습니다." if event["verification_status"] == "NOT_COMPARABLE"
                                 else "해당 영역에서 변경 가능성이 감지되었습니다. (미검증)"),
            "이전 판독": semantic.get("before_value") or "", "이후 판독": semantic.get("after_value") or "",
            "객체": semantic.get("element_type") or "", "공간": semantic.get("room_name") or "",
            "Reference geometry": json.dumps(event["reference_geometry"], ensure_ascii=False),
            "Target geometry": json.dumps(event["target_geometry"], ensure_ascii=False),
            "사유": "; ".join(sorted(set(event.get("verification_reason_codes", []) +
                                         semantic.get("reason_codes", [])))),
            "Evidence IDs": "; ".join(event["source_evidence_ids"]),
        }
        row["설명"] = display_description(row, semantic)
        rows.append(row)
    return rows


def display_description(row, semantic):
    generic_descriptions = {
        "해당 영역에서 변경 가능성이 감지되었습니다. 상세 내용은 미검증입니다.",
        "해당 영역에서 변경 가능성이 감지되었습니다. (미검증)",
    }
    if row["검증 상태"] == "NOT_COMPARABLE":
        return "해당 영역은 비교할 수 없습니다."
    if semantic.get("customer_description_ko"):
        return semantic["customer_description_ko"]
    description = semantic.get("description_ko")
    if description and description not in generic_descriptions:
        return semantic["description_ko"]
    if "READING_CONFLICT" in semantic.get("reason_codes", []):
        return "문자 판독이 서로 달라 내용을 읽을 수 없습니다."
    before, after = semantic.get("before_value"), semantic.get("after_value")
    room = semantic.get("room_name")
    location = f"{room} 인근: " if room else ""
    if before and after:
        if semantic.get("semantic_change_type") in ("NUMERIC_CHANGED", "TEXT_CHANGED"):
            subject = "수치 표기" if semantic["semantic_change_type"] == "NUMERIC_CHANGED" else "문자 표기"
            return f"{subject}가 ‘{before}’에서 ‘{after}’ 표기로 바뀌었습니다."
        return (f"{location}Reference에서 ‘{before}’, Target에서 ‘{after}’ 표기가 관측되었습니다. "
                "동일 대상 여부는 확인되지 않았습니다.")
    if before or after:
        side, value = ("Reference", before) if before else ("Target", after)
        return f"{location}{side}에서 ‘{value}’ 표기가 관측되었습니다."
    if room:
        return (f"{room} 인근에서 변경 후보가 검출되었습니다. "
                "문자·기호 판독 근거가 없어 구체적인 내용은 미검증입니다.")
    return ("도면에서 변경 후보가 검출되었지만, 문자·기호 판독 근거가 없어 "
            "구체적인 내용은 미검증입니다.")


def export_csv(rows):
    return csv_bytes([row for row in rows if row["검증 상태"] in
                      ("CONFIRMED", "REVIEW", "NOT_COMPARABLE")], COLUMNS)


def render_events(image, events, rows, role, *, selected=None):
    canvas = image.copy()
    by_id = {event["event_id"]: event for event in events}
    color = (220, 80, 10) if role == "reference" else (0, 0, 230)
    for row in rows:
        event = by_id[row["Event ID"]]
        for geometry in event[role + "_geometry"]:
            if geometry["status"] == "UNAVAILABLE":
                continue
            left, top, right, bottom = geometry["bbox"]
            h, w = image.shape[:2]
            x1, x2 = max(0, math.floor(left)), min(w, math.ceil(right))
            y1, y2 = max(0, math.floor(top)), min(h, math.ceil(bottom))
            if x1 >= x2 or y1 >= y2:
                continue
            thickness = 3 if selected == row["번호"] else 1
            label = str(row["번호"])
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, thickness)
            origin = (min(x1, max(0, w - text_width - 1)), min(h - 1, max(text_height, y1 - 3)))
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        .45, color, thickness, cv2.LINE_AA)
            break
    return canvas


def crop_event(image, event, role):
    geometry = next((geo for geo in event[role + "_geometry"] if geo["status"] != "UNAVAILABLE"), None)
    if geometry is None:
        return None, "UNAVAILABLE"
    x1, y1, x2, y2 = geometry["bbox"]
    h, w = image.shape[:2]
    left, top = max(0, math.floor(x1) - 20), max(0, math.floor(y1) - 20)
    right, bottom = min(w, math.ceil(x2) + 20), min(h, math.ceil(y2) + 20)
    if left >= right or top >= bottom:
        return None, geometry["status"]
    return image[top:bottom, left:right].copy(), geometry["status"]
