"""Connect the existing comparison stages to live user inputs."""
import logging
import os
import time
from pathlib import Path

from comparison_validation.stage07_evidence_fusion.integrated_runner import run_from_frames
from comparison_validation.stage07_evidence_fusion.run_live_ocr import MODELS, observe_independently
from floorplan_change.change_verification import assess_change, assess_sameness, integrity_check, verify_events
from floorplan_change.pipeline import run_pipeline
from floorplan_change.semantic_grounding import extract_pdf_label_frame_observations
from floorplan_change.semantic_interpretation import interpret_events, load_ontology


LOG = logging.getLogger(__name__)


def _customer_visible_events(events, evidence):
    evidence_by_id = {item["evidence_id"]: item for item in evidence}

    def is_candidate(evidence_id):
        item = evidence_by_id.get(evidence_id)
        if item is None or not item["event_eligible"]:
            return False
        if item["source_algorithm"] == "R":
            return True
        if item["source_algorithm"] == "T1":
            correspondence = item["observations"].get("correspondence", {})
            return correspondence.get("status") == "ONE_TO_ONE"
        return False

    return [
        event for event in events
        if event["source_evidence_ids"]
        and all(is_candidate(evidence_id) for evidence_id in event["source_evidence_ids"])
    ]


def run_customer_comparison(reference, target, config, sources, ground_truth=None):
    start = time.perf_counter()
    raster = run_pipeline(reference, target, config=config, ground_truth=ground_truth)
    timings = {"raster_seconds": time.perf_counter() - start}
    alignment = raster["alignment_result"]
    status = {"raster": "COMPLETED", "geometry_native_vector_cooperation": "RESEARCH_ONLY",
              "ppocrv5": "NOT_RUN_CONFIGURED"}
    if alignment.validation_status != "VERIFIED":
        status.update(fusion="NOT_RUN_UNVERIFIED_ALIGNMENT", ontology="NOT_RUN",
                      ppocrv6="NOT_RUN_UNVERIFIED_ALIGNMENT")
        return {**raster, "customer": {"status": status, "timings": timings, "events": [],
                                      "evidence": [], "interpretations": []}}

    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    observations = []
    model_root = Path.home() / ".paddlex" / "official_models"
    for engine in ("ppocrv6",):
        models = MODELS[engine]
        if any(not (model_root / model).is_dir() for model in models):
            status[engine] = "MODEL_UNAVAILABLE"
            continue
        begin = time.perf_counter()
        try:
            found, details = observe_independently(reference, target, raster, engines=(engine,))
        except Exception as exc:
            LOG.exception("Live %s inference failed", engine)
            status[engine] = f"FAILED: {type(exc).__name__}: {exc}"
        else:
            observations.extend(found)
            status[engine] = f"COMPLETED: {len(found)} observations"
            timings[engine] = details[engine]
        timings[engine + "_seconds"] = time.perf_counter() - begin

    native = tuple(data for _, data in sources) if all(
        frame.source_type == "PDF" for frame in (reference, target)) else None
    begin = time.perf_counter()
    bundle = None
    try:
        bundle = run_from_frames(reference, target, config, observations,
                                 native_pdf_paths=native, raster_result=raster)
        fused = bundle["fused"]
        native_words = bundle["native_report"].get("words", {})
        native_ids = [word["observation_id"] for side in native_words.values() for word in side["words"]]
        evidence = fused["evidence"]
        by_id = integrity_check(evidence, fused["events"], reference=reference, target=target,
                                transform_id=alignment.reference_to_target.transform_id,
                                inverse_transform_id=alignment.target_to_reference.transform_id,
                                native_observation_ids=native_ids)
        assessments = {eid: assess_change(item, assess_sameness(item))
                       for eid, item in by_id.items() if item["event_eligible"]}
        events = _customer_visible_events(verify_events(fused["events"], assessments), evidence)
    except Exception as exc:
        LOG.exception("Evidence fusion or verification failed; preserving raster result and OCR observations")
        status.update(fusion=f"FAILED: {type(exc).__name__}: {exc}", ontology="NOT_RUN")
        timings["fusion_verification_seconds"] = time.perf_counter() - begin
        return {**raster, "customer": {"status": status, "timings": timings,
                                      "events": [] if bundle is None else bundle["fused"]["events"],
                                      "evidence": [] if bundle is None else bundle["fused"]["evidence"],
                                      "interpretations": [], "ocr_observations": observations}}
    timings["fusion_verification_seconds"] = time.perf_counter() - begin
    status["fusion"] = "COMPLETED"
    status["native_text"] = "COMPLETED" if native is not None else "UNSUPPORTED_NON_PDF_PAIR"
    status["t1_t2"] = "COMPLETED" if observations else "NO_OCR_OBSERVATIONS"
    label_frames_by_role = {}
    if native is not None:
        try:
            label_frames_by_role = {
                frame.role: extract_pdf_label_frame_observations(frame, source)
                for frame, (_, source) in zip((reference, target), sources)
            }
        except Exception as exc:
            LOG.exception("PDF label-frame extraction failed; semantic interpretation will continue without it")
            status["space_label_frames"] = f"FAILED: {type(exc).__name__}: {exc}"
            label_frames_by_role = {}
        else:
            rectangle_count = sum(len(items) for items in label_frames_by_role.values())
            status["space_label_frames"] = (
                f"COMPLETED: {rectangle_count} vector rectangles" if rectangle_count
                else "NO_VECTOR_RECTANGLES")
    else:
        status["space_label_frames"] = "UNSUPPORTED_NON_PDF_PAIR"
    begin = time.perf_counter()
    ontology = load_ontology()
    try:
        interpretations = interpret_events(events, evidence, ontology,
                                           label_frames_by_role=label_frames_by_role)
    except Exception as exc:
        LOG.exception("Semantic interpretation failed; preserving original events")
        interpretations = []
        status["ontology"] = f"INTERPRETATION_FAILED: {type(exc).__name__}: {exc}"
    else:
        status["ontology"] = "COMPLETED" if ontology.available else "UNAVAILABLE: " + str(ontology.inventory.get("error"))
    timings["semantic_seconds"] = time.perf_counter() - begin
    timings["total_seconds"] = time.perf_counter() - start
    return {**raster, "customer": {"status": status, "timings": timings, "events": events,
                                  "evidence": evidence, "interpretations": interpretations,
                                  "relationships": fused["relationships"], "assessments": assessments,
                                  "native_report": bundle["native_report"],
                                  "ocr_observations": observations, "raw_added": bundle["raw_added"],
                                  "raw_removed": bundle["raw_removed"], "t2_masks": bundle["t2_masks"]}}
