"""Run: python -m streamlit run app.py"""
from pathlib import Path
from contextlib import nullcontext
import hashlib
import logging
import os
from threading import Lock
from urllib.error import URLError
import cv2
import streamlit as st
from floorplan_change import Config
from floorplan_change.roi import validate_polygon
from floorplan_change.ui.pdf_loader import pdf_count, load_frame_bytes, sample_sources
from floorplan_change.ui.roi_editor import roi_editor
from floorplan_change.ui.customer_pipeline import run_customer_comparison
from floorplan_change.ui.event_view import customer_rows, display_description, export_csv, raster_customer_events, render_events
from floorplan_change.ui.event_component import CSS as VIEW_CSS, HTML as VIEW_HTML, JS as VIEW_JS, event_viewer


CLOUD_DEPLOYMENT = os.environ.get("FSCD_CLOUD_DEPLOYMENT") == "1"


@st.cache_resource(show_spinner=False, max_entries=1)
def cloud_comparison_lock():
    from floorplan_change.cloud_deployment import ensure_cloud_models

    ensure_cloud_models()
    return Lock()


def rectangle_points(value):
    points = validate_polygon(value)
    if (len(points) != 4 or points != ((points[0][0], points[0][1]),
                                        (points[2][0], points[0][1]),
                                        (points[2][0], points[2][1]),
                                        (points[0][0], points[2][1])) or
            points[0][0] >= points[2][0] or points[0][1] >= points[2][1]):
        raise ValueError("고객 UI에서는 사각형 ROI를 다시 선택하세요.")
    return points


def clear_source_state():
    for key in list(st.session_state):
        if key.startswith(("selected_subject_", "subject_error_", "roi_text_", "roi_method_", "subject_roi_")):
            st.session_state.pop(key, None)
    st.session_state.pop("result", None)
    st.session_state.pop("page_results", None)
    st.session_state.pop("base_reference_page", None)
    st.session_state.pop("compare_error", None)


st.set_page_config(page_title="건축물 변경 비교", layout="wide", initial_sidebar_state="expanded")
viewer = st.components.v2.component("fscd_event_viewer", html=VIEW_HTML, css=VIEW_CSS, js=VIEW_JS)
st.title("건축물 변경 비교")
st.caption("대상 건축물의 외곽을 ROI로 선택한 뒤 그 안에서만 변경을 찾습니다. ROI 밖의 치수선·표제란·다른 도면은 제외합니다.")
comparison_lock = None
if CLOUD_DEPLOYMENT:
    st.warning("공개 실험 앱입니다. 업로드한 자료는 미국의 Streamlit 서버에서 처리됩니다. "
               "기밀·개인정보가 포함된 도면은 업로드하지 마세요. 파일당 최대 20 MB입니다.")
    st.caption("기존 PP-OCRv6 영어·중국어 중심 모델을 사용하며 한글 인식은 보장하지 않습니다. "
               "동시에 한 건씩 비교하며, 대형 도면의 메모리·처리 시간은 보장하지 않습니다.")
    try:
        with st.spinner("공식 OCR 모델을 준비하고 SHA-256을 확인합니다. 최초 실행에는 다운로드가 필요합니다."):
            comparison_lock = cloud_comparison_lock()
    except (OSError, ValueError, URLError) as exc:
        logging.getLogger(__name__).exception("Cloud OCR model provisioning failed")
        st.error(f"OCR 모델 준비 실패: {exc}")
        st.stop()
sample = False if CLOUD_DEPLOYMENT else st.sidebar.checkbox("프로젝트 샘플 PDF 사용", value=False)
if sample:
    try:
        sources = sample_sources(Path(__file__).resolve().parent)
    except OSError:
        st.error("프로젝트 샘플 PDF를 찾을 수 없습니다.")
        st.stop()
else:
    uploads = [st.sidebar.file_uploader(f"{side} 파일", type=["pdf", "png", "jpg", "jpeg", "bmp", "tif", "tiff"])
               for side in ("Ref", "Target")]
    if any(upload is None for upload in uploads):
        if st.session_state.get("source_files") is not None:
            clear_source_state()
            st.session_state.pop("source_files", None)
        st.info("왼쪽 메뉴에서 Ref와 Target 이미지 또는 PDF를 선택하세요.")
        left, right = st.columns(2)
        left.info("Reference 도면을 선택하세요.")
        right.info("Target 도면을 선택하세요.")
        st.stop()
    sources = [(upload.name, upload.getvalue()) for upload in uploads]

source_ids = tuple(hashlib.sha256(data).hexdigest() for _, data in sources)
source_files = tuple((name, source_id) for (name, _), source_id in zip(sources, source_ids))
previous_source_files = st.session_state.get("source_files")
reference_only_changed = (previous_source_files is not None and
                          previous_source_files[0] != source_files[0] and
                          previous_source_files[1] == source_files[1])
if previous_source_files != source_files:
    clear_source_state()
    st.session_state["source_files"] = source_files

try:
    pages = []
    for side, (name, data) in zip(("Ref", "Target"), sources):
        if Path(name).suffix.lower() == ".pdf":
            count = pdf_count(data)
            if not count:
                raise ValueError("페이지가 없는 PDF입니다.")
            page_key = f"{side}_page_" + hashlib.sha256(data).hexdigest()[:12]
            if page_key not in st.session_state:
                st.session_state[page_key] = min(4, count) if sample else 1
            if side == "Ref" and reference_only_changed:
                previous_page = st.session_state.get("Ref_page_" + previous_source_files[0][1][:12])
                if previous_page is not None and 1 <= previous_page <= count:
                    st.session_state[page_key] = previous_page
            page = st.sidebar.number_input(f"{side} Page", 1, count, key=page_key)
        else:
            page = 1
        pages.append(page)
    if st.session_state.get("base_reference_page", pages[0]) != pages[0]:
        st.session_state.pop("result", None)
        st.session_state.pop("page_results", None)
    st.session_state["base_reference_page"] = pages[0]
    render_scales = (2., 2.)
    if st.session_state.get("render_scales", render_scales) != render_scales:
        st.session_state.pop("result", None)
        st.session_state.pop("page_results", None)
    st.session_state["render_scales"] = render_scales
    def raster(data, name, page, scale, role):
        return load_frame_bytes(data, name, role, page, scale)

    load_raster = raster if CLOUD_DEPLOYMENT else st.cache_data(show_spinner=False, max_entries=4)(raster)
    ref_frame, target_frame = [load_raster(data, name, page, scale, role)
                              for (name, data), page, scale, role in zip(
                                  sources, pages, render_scales, ("REFERENCE", "TARGET"))]
    ref_image, target_image = ref_frame.image, target_frame.image
except (ValueError, OSError, cv2.error) as exc:
    st.session_state.pop("result", None)
    st.error(f"입력 확인: {exc}")
    st.stop()

# Regions belong to a Target document/page. Zoom may change without changing
# normalized coordinates; a new document/page must start with no selection.
image_id = hashlib.sha256(sources[1][1]+str(pages[1]).encode()).hexdigest()[:20]
selection_key = "selected_subject_"+image_id
event_key = "subject_event_"+image_id
error_key = "subject_error_"+image_id
pair_key = (source_ids, tuple(pages))
page_results = st.session_state.setdefault("page_results", {})
if st.session_state.get(selection_key):
    try:
        rectangle_points(st.session_state[selection_key])
    except ValueError as exc:
        st.session_state.pop(selection_key, None)
        st.session_state[error_key] = str(exc)


def current_config():
    return Config(roi_polygon=st.session_state.get(selection_key))


def comparison_fingerprint(config):
    return hashlib.sha256(repr((source_ids, [name for name, _ in sources],
                                pages, render_scales, config)).encode()).hexdigest()


config = current_config()
fingerprint = comparison_fingerprint(config)
stored = page_results.get(pair_key)
if not st.session_state.get(selection_key) or (stored is not None and stored["fingerprint"] != fingerprint):
    page_results.pop(pair_key, None)
    st.session_state.pop("result", None)
elif stored is not None:
    st.session_state.result = stored["result"]
else:
    st.session_state.pop("result", None)

if not st.session_state.get("result"):
    st.write("오른쪽 도면에서 비교할 건축물을 드래그하여 선택하세요.")
    left, right = st.columns(2)
    left.caption("Reference 원본")
    right.caption("Target 원본 · 비교 영역 선택")
    left.image(ref_image, channels="BGR", width="stretch")
    with right:
        event = roi_editor(target_image, image_id, st.session_state.get(selection_key),
                           source_key=hashlib.sha256(repr(source_files[0]).encode()).hexdigest()[:12])
    if (event and event.get("image_id") == image_id and event.get("event_id") != st.session_state.get(event_key)):
        st.session_state[event_key] = event.get("event_id")
        st.session_state.pop(selection_key, None)
        st.session_state.pop(error_key, None)
        st.session_state.pop("compare_error", None)
        st.session_state.pop("result", None)
        page_results.pop(pair_key, None)
        if event.get("state") == "complete":
            try:
                st.session_state[selection_key] = rectangle_points(event.get("points"))
            except ValueError as exc:
                st.session_state[error_key] = str(exc)
    if st.session_state.get(error_key):
        st.error(st.session_state[error_key])
    config = current_config()
    fingerprint = comparison_fingerprint(config)

if not st.session_state.get(selection_key):
    st.sidebar.info("대상 건축물의 ROI를 먼저 선택하세요.")
if st.session_state.get("compare_error"):
    st.error(st.session_state["compare_error"])
st.sidebar.caption("차이점 찾기")
if st.sidebar.button("Compare", type="primary", disabled=not bool(st.session_state.get(selection_key))):
    st.session_state.pop("result", None)
    st.session_state.pop("compare_error", None)
    try:
        with st.spinner("선택한 건축물을 정렬하고 ROI 안의 변경을 찾고 있습니다…"):
            with comparison_lock if comparison_lock is not None else nullcontext():
                st.session_state.result = run_customer_comparison(ref_frame, target_frame, config, sources)
            st.session_state.fingerprint = fingerprint
            page_results[pair_key] = {"fingerprint": fingerprint, "result": st.session_state.result}
        st.rerun()
    except (ValueError, OSError, cv2.error) as exc:
        page_results.pop(pair_key, None)
        st.session_state["compare_error"] = str(exc)
        st.rerun()

result = st.session_state.get("result")
if result:
    if st.button("비교 영역 다시 선택"):
        page_results.pop(pair_key, None)
        st.session_state.pop("result", None)
        st.rerun()
    customer = result["customer"]
    if customer["status"].get("fusion") != "COMPLETED":
        st.warning("문자와 의미 분석을 완료하지 못해 이미지의 시각적 차이만 표시합니다.")
    elif not customer["status"]["ppocrv6"].startswith("COMPLETED"):
        st.warning("일부 문자 분석을 완료하지 못해 설명이 제한될 수 있습니다.")
    if customer["status"].get("ontology", "").startswith(("UNAVAILABLE", "INTERPRETATION_FAILED")):
        st.warning("의미 해석이 제한되어 일반 설명을 사용합니다. 원본 근거는 유지됩니다.")
    fusion_completed = customer["status"].get("fusion") == "COMPLETED"
    if fusion_completed:
        events, interpretations = customer["events"], customer["interpretations"]
    else:
        events, interpretations = raster_customer_events(result, ref_frame, target_frame)
    rows = customer_rows(events, interpretations, pages)
    semantics = {item["event_id"]: item for item in interpretations}
    display_rows = [{**row, "설명": display_description(row, semantics.get(row["Event ID"], {}))}
                    for row in rows]
    with st.container():
        st.write(f"차이 후보 {len(rows)}개 · 실제 변경과 다를 수 있습니다.")
        if fusion_completed:
            st.caption(
                "Raster 차이와 양쪽 OCR이 1:1로 대응된 판독 차이만 목록에 표시합니다. "
                "나머지 OCR·영상 잔차·PDF 텍스트 근거는 보존하지만 개별 변경 후보로 나열하지 않습니다."
            )
        st.caption("파랑: Reference · 빨강: Target")
        page_size = 50
        page_number = st.number_input("후보 표시 페이지", min_value=1,
                                      max_value=max(1, (len(rows) + page_size - 1) // page_size), value=1)
        shown = display_rows[(page_number - 1) * page_size:page_number * page_size]
        choices = [row["번호"] for row in rows]
        select_key = "selected_event_" + fingerprint
        viewer_key = "event_viewer_" + fingerprint
        if shown and st.session_state.get(select_key) not in [row["번호"] for row in shown]:
            st.session_state[select_key] = shown[0]["번호"]
        selected = st.session_state.get(select_key) if choices else None

        def choose_from_viewer():
            clicked = st.session_state[viewer_key].clicked
            if clicked in choices:
                st.session_state[select_key] = clicked

        event_viewer(viewer, ref_image, target_image, events, shown, selected,
                     key=viewer_key, on_clicked_change=choose_from_viewer)
        st.subheader("변경 결과")
        st.caption(f"현재 {len(shown)}개 / 전체 {len(rows)}개 · 도면의 번호와 목록을 선택해 연결합니다.")
        if not rows:
            st.info("표시할 변경 후보가 없습니다. 감지되지 않은 변경이 없다는 뜻은 아닙니다.")
        def choose_from_list(number):
            st.session_state[select_key] = number

        for row in shown:
            label = f"{row['번호']}. {row['설명']}"
            st.button(label, key=f"change_{fingerprint}_{row['번호']}", on_click=choose_from_list,
                      args=(row["번호"],), type="primary" if row["번호"] == selected else "secondary",
                      width="stretch")
        export_rows = [row for row in rows if row["검증 상태"] in ("CONFIRMED", "REVIEW")]
        display = render_events(target_image, events, export_rows, "target")
        ok, png = cv2.imencode(".png", display)
        if not ok:
            raise OSError("Target PNG 생성에 실패했습니다.")
        st.download_button("변경 이미지 PNG", png.tobytes(),
                           f"target_ref{pages[0]}_target{pages[1]}.png", "image/png")
        st.download_button("CSV 다운로드", export_csv(rows),
                           f"changes_ref{pages[0]}_target{pages[1]}.csv", "text/csv")
        coverage = result["alignment"]["comparison_coverage"]
        if coverage < .995:
            st.info(f"건축물 ROI의 {coverage:.1%}를 비교했습니다. Ref와 겹치지 않는 영역은 제외했습니다.")
        if not result["structural_candidates"]:
            st.info("구조 변경 후보가 없습니다. 비구조 차이와 검토 후보는 변경 목록에서 확인하세요.")
