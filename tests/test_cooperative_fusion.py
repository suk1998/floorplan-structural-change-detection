import copy
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pymupdf

from floorplan_change.cooperative_fusion import (
    CooperativeSettings, ObservationNotComparable, _native_fragment_associations, run_cooperative_fusion,
)
from floorplan_change.cooperative_line_association import reconstruct_line_association
from floorplan_change.cooperative_spatial import LocalGeometry, LocalNativePDF
from floorplan_change.ui.pdf_loader import load_frame_bytes
from tests.test_lsd_change import _alignment
from tests.test_stage07_evidence_fusion import evidence


def bundle(items):
    for item in items:
        item["lineage"].update(reference_source_sha256="refhash", target_source_sha256="targethash",
                               source_observation_ids=item["source_observation_ids"])
    mask = np.ones((64, 64), dtype=bool)
    zeros = np.zeros_like(mask)
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    return {"evidence": items, "events": [{"event_id": "old:" + item["evidence_id"],
                                            "source_evidence_ids": [item["evidence_id"]]}
                                           for item in items if item["event_eligible"]],
            "reference_frame_id": "ref", "target_frame_id": "target", "transform_id": "r2t",
            "source_hashes": {"REFERENCE": "refhash", "TARGET": "targethash"},
            "comparable_mask": mask, "raw_added": zeros.copy(), "raw_removed": zeros.copy(),
            "retained_added": zeros.copy(), "retained_removed": zeros.copy(),
            "aligned_reference": image.copy(), "target_image": image.copy()}


def original_ocr(identifier, role, box, text):
    item = evidence("OBS:" + identifier, "ppocrv5", box)
    item["event_eligible"] = False
    item["source_observation_ids"] = [identifier]
    item["observations"]["raw_observation"] = {
        "observation_id": identifier, "frame_role": role,
        "frame_id": "ref" if role == "REFERENCE" else "target", "raw_text": text, "source_lineage": []}
    return item


def detected(request, text=None):
    role = request["role"]
    oid = "new-" + role
    return {"observation_id": oid, "role": role, "geometry_status": "OBSERVED",
            "comparison_bbox": request["comparison_bbox"], "native_bbox": request["comparison_bbox"],
            "raw_text": text, "kind": "DETECTOR", "lineage": {"source": request["request_id"]}}


class CooperativeFusionTests(unittest.TestCase):
    def test_text_to_suppressed_raw_is_review_only_and_preserved(self):
        text = evidence("T1:1", "T1", [10, 10, 20, 20])
        text["observations"].update(before="1,600", after="1,580")
        suppressed = evidence("R:suppressed:1", "R_SUPPRESSED", [12, 12, 15, 15])
        suppressed["event_eligible"] = False
        data = bundle([text, suppressed])
        data["raw_added"][12, 12] = True
        data["raw_removed"][12, 13] = True
        originals, events = copy.deepcopy(data["evidence"]), copy.deepcopy(data["events"])
        result = run_cooperative_fusion(data, {}, CooperativeSettings(max_ocr_calls=0))
        raw = [r for r in result["requests"] if r["kind"] == "RAW_RASTER_REVIEW"]
        self.assertEqual(len(raw), 1)
        final = result["hypotheses"][-1]
        self.assertEqual(final["local_physical_observations"][0]["counts"]["added"]["suppressed"], 1)
        self.assertEqual(final["status"], "REVIEW")
        self.assertEqual(data["evidence"], originals)
        self.assertEqual(data["events"], events)
        self.assertTrue(any(t["changed_fields"] == ["local_physical_observations"]
                            for t in result["decision_revisions"]))

    def test_detector_reconstructs_pairs_and_crop_reading_does_not_invent_polygon(self):
        item = evidence("T1:missing", "T1", [10, 10, 20, 20])
        item["observations"]["text_relation"] = "UNMATCHED_REFERENCE"
        data = bundle([item, original_ocr("old-ref", "REFERENCE", [10, 10, 20, 20], "2")])

        def observer(request):
            if request["kind"] == "LOCAL_OCR_DETECT":
                observations = [detected(request)] if request["role"] == "TARGET" else []
            else:
                detection = request["detector_observation"]
                observation = {"observation_id": "reading-" + request["role"], "role": request["role"],
                               "geometry_status": "OBSERVED" if detection else "INPUT_CROP",
                               "comparison_bbox": request["comparison_bbox"], "native_bbox": request["comparison_bbox"],
                               "raw_text": "1", "kind": "READING", "lineage": {"request": request["request_id"]}}
                if detection:
                    observation["detector_observation_id"] = detection["observation_id"]
                observations = [observation]
            return {"coverage_status": "FULL", "observations": observations}

        result = run_cooperative_fusion(data, {"ocr": observer})
        final = result["hypotheses"][-1]
        self.assertEqual(final["candidate_pair_count"], 1)
        pair = final["candidate_pairs"][0]
        self.assertEqual((pair["reference_observation_id"], pair["target_observation_id"]),
                         ("old-ref", "new-TARGET"))
        self.assertEqual(pair["after_candidates"], ["1"])
        self.assertEqual(final["status"], "REVIEW")
        self.assertTrue(any(o["geometry_status"] == "INPUT_CROP" for o in result["observations"]))
        self.assertNotIn("reading-REFERENCE", [p["reference_observation_id"] for p in final["candidate_pairs"]])
        self.assertGreaterEqual(len(result["decision_revisions"]), 2)

    def test_ocr_failures_and_budget_keep_physical_candidates(self):
        items = [evidence("R:a", "R", [5, 5, 10, 10]), evidence("R:b", "R", [30, 30, 35, 35])]
        data = bundle(items)
        def failure(_request):
            raise RuntimeError("model unavailable")
        result = run_cooperative_fusion(data, {"ocr": failure},
                                        CooperativeSettings(max_ocr_calls=1, max_rounds=2))
        self.assertEqual({i for site in result["sites"] for i in site["member_evidence_ids"]}, {"R:a", "R:b"})
        self.assertTrue(any(r["status"] == "FAILED" for r in result["requests"]))
        self.assertTrue(any(r["status"] == "NOT_PROCESSED_LIMIT" for r in result["requests"]))
        self.assertTrue(all(h["status"] == "REVIEW" for h in result["hypotheses"]))
        self.assertTrue(all(c["sensitivity_status"] == "UNVALIDATED" for c in result["capabilities"]))

    def test_nontransitive_site_and_unlocated_evidence_are_preserved(self):
        a = evidence("a", "R", [1, 1, 11, 11])
        b = evidence("b", "R", [9, 1, 19, 11])
        c = evidence("c", "R", [17, 1, 27, 11])
        missing = evidence("d", "R", [1, 1, 2, 2])
        missing["comparison_geometry"].update(status="UNAVAILABLE", bbox=None, reason_codes=["MISSING"])
        result = run_cooperative_fusion(bundle([c, missing, b, a]), {},
                                        CooperativeSettings(max_rounds=0))
        self.assertEqual(len(result["sites"]), 2)
        self.assertEqual(result["unlocated_evidence_ids"], ["d"])
        self.assertEqual(result["sites"][0]["member_evidence_ids"], ["a", "b"])
        self.assertEqual(result["sites"][1]["member_evidence_ids"], ["c"])
        self.assertIn(result["sites"][1]["site_id"], result["sites"][0]["possible_related_site_ids"])

    def test_invalid_frame_mask_and_detector_output_are_reported(self):
        item = evidence("R:a", "R", [5, 5, 10, 10])
        data = bundle([item])
        data["retained_added"][0, 0] = True
        with self.assertRaisesRegex(ValueError, "subset"):
            run_cooperative_fusion(data, {})
        data["retained_added"][0, 0] = False
        item["transform_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            run_cooperative_fusion(data, {})
        item["transform_id"] = "r2t"
        def invalid(request):
            obs = detected(request)
            obs["geometry_status"] = "INPUT_CROP"
            return {"coverage_status": "FULL", "observations": [obs]}
        result = run_cooperative_fusion(data, {"ocr": invalid},
                                        CooperativeSettings(max_ocr_calls=1))
        self.assertEqual(result["requests"][0]["status"], "FAILED")
        self.assertIn("Detector output", result["requests"][0]["error"])
        self.assertEqual(result["observations"], [])

    def test_partial_coverage_and_no_detection_do_not_erase_candidate(self):
        item = evidence("T1:partial", "T1", [0, 0, 8, 8])
        item["observations"].update(before="2", after="1")
        data = bundle([item])
        data["comparable_mask"][:4, :4] = False
        result = run_cooperative_fusion(
            data, {"ocr": lambda _: {"coverage_status": "PARTIAL", "observations": []}},
            CooperativeSettings(max_ocr_calls=2))
        raw = next(r for r in result["requests"] if r["kind"] == "RAW_RASTER_REVIEW")
        self.assertEqual(raw["coverage_status"], "PARTIAL")
        local = [c for c in result["capabilities"]
                 if c["algorithm"] == "LOCAL_OCR" and c["execution_status"] == "COMPLETED"]
        self.assertTrue(local)
        self.assertTrue(all(c["observation_status"] == "NO_OBSERVATION" for c in local))
        self.assertTrue(all(h["status"] == "REVIEW" for h in result["hypotheses"]))

    def test_not_comparable_is_distinct_from_failed_inference(self):
        data = bundle([evidence("R:a", "R", [5, 5, 10, 10])])
        def no_coverage(_request):
            raise ObservationNotComparable("outside coverage")
        result = run_cooperative_fusion(data, {"ocr": no_coverage},
                                        CooperativeSettings(max_ocr_calls=1))
        request = next(r for r in result["requests"] if r["status"] == "NOT_COMPARABLE")
        self.assertEqual(request["coverage_status"], "NONE")
        self.assertEqual(result["hypotheses"][0]["status"], "REVIEW")

    def test_physical_only_detector_is_followed_by_recognition(self):
        data = bundle([evidence("R:a", "R", [5, 5, 10, 10])])
        def observer(request):
            if request["kind"] == "LOCAL_OCR_DETECT":
                records = [detected(request)]
            else:
                detector = request["detector_observation"]
                records = [{"observation_id": "read-" + request["role"], "role": request["role"],
                            "geometry_status": "OBSERVED", "comparison_bbox": detector["comparison_bbox"],
                            "native_bbox": detector["native_bbox"], "raw_text": "X",
                            "kind": "READING", "detector_observation_id": detector["observation_id"],
                            "lineage": {"request": request["request_id"]}}]
            return {"coverage_status": "FULL", "observations": records}
        result = run_cooperative_fusion(data, {"ocr": observer})
        calls = [r for r in result["requests"] if r["status"] == "COMPLETED"]
        self.assertEqual([r["kind"] for r in calls].count("LOCAL_OCR_RECOGNIZE"), 2)
        self.assertEqual(result["hypotheses"][-1]["status"], "REVIEW")

    def test_geometry_and_native_pdf_reobserve_and_feed_ocr_candidates(self):
        def pdf(with_text):
            doc = pymupdf.open()
            page = doc.new_page(width=80, height=80)
            offset = 0 if with_text else 5
            page.draw_line((10 + offset, 45), (50 + offset, 45), color=(0, 0, 0), width=1)
            if with_text:
                page.insert_text((10, 30), "HELLO", fontsize=10)
            data = doc.tobytes()
            doc.close()
            return data

        with tempfile.TemporaryDirectory() as temp:
            paths = {"REFERENCE": Path(temp) / "reference.pdf", "TARGET": Path(temp) / "target.pdf"}
            frames = {}
            for role, has_text in (("REFERENCE", True), ("TARGET", False)):
                raw = pdf(has_text)
                paths[role].write_bytes(raw)
                frames[role] = load_frame_bytes(raw, paths[role].name, role, zoom=1)
            ref, target = frames["REFERENCE"], frames["TARGET"]
            mask = np.ones((80, 80), bool)
            alignment = _alignment(ref, target, [[1, 0, 5], [0, 1, 0], [0, 0, 1]], mask)
            item = evidence("geometry-seed", "G0", [12, 15, 62, 50])
            data = bundle([item])
            data.update(reference_frame_id=ref.frame_id, target_frame_id=target.frame_id,
                        transform_id=alignment.reference_to_target.transform_id,
                        source_hashes={"REFERENCE": ref.source_sha256, "TARGET": target.source_sha256},
                        comparable_mask=mask, raw_added=np.zeros_like(mask), raw_removed=np.zeros_like(mask),
                        retained_added=np.zeros_like(mask), retained_removed=np.zeros_like(mask),
                        aligned_reference=cv2.warpAffine(ref.image, np.float32([[1, 0, 5], [0, 1, 0]]),
                                                         (80, 80), borderValue=(255, 255, 255)),
                        target_image=target.image.copy())
            item["reference_frame_id"], item["target_frame_id"] = ref.frame_id, target.frame_id
            item["transform_id"] = data["transform_id"]
            for name, frame_id in (("reference_geometry", ref.frame_id),
                                   ("target_geometry", target.frame_id),
                                   ("comparison_geometry", target.frame_id)):
                item[name]["frame_id"] = frame_id
                item[name]["coordinate_id"] = frame_id + ":native"
            item["lineage"].update(reference_source_sha256=ref.source_sha256,
                                   target_source_sha256=target.source_sha256)
            original = copy.deepcopy(data["evidence"])
            calls = []

            def ocr(request):
                calls.append(request)
                return {"coverage_status": "FULL",
                        "observations": [detected(request)] if request["role"] == "TARGET" else []}

            result = run_cooperative_fusion(
                data, {"geometry": LocalGeometry(data),
                       "native_pdf": LocalNativePDF(frames, paths, alignment, mask), "ocr": ocr},
                CooperativeSettings(max_rounds=1, max_ocr_calls=2, max_spatial_sites=1))
            final = result["hypotheses"][-1]
            local = final["local_physical_observations"]
            geometry = next(x for x in local if x["source"] == "FRESH_LOCAL_LSD_AND_OTSU_REGIONS")
            native = [x for x in local if x["source"] == "FRESH_NATIVE_PDF_PATHS"]
            self.assertGreater(geometry["counts"]["REFERENCE"]["lines_total"], 0)
            self.assertTrue(any(x["vector_count"] for x in native))
            self.assertTrue(final["native_line_comparison"]["line_candidate_links"])
            self.assertFalse(final["native_line_comparison"]["truncated"])
            self.assertEqual(next(x for x in native if x["role"] == "TARGET")["word_count"], 0)
            word = next(x for x in result["observations"] if x.get("raw_text") == "HELLO")
            self.assertAlmostEqual(word["comparison_bbox"][0] - word["native_bbox"][0], 5)
            ocr_capability = next(c for c in result["capabilities"]
                                  if c["algorithm"] == "LOCAL_OCR" and c["role"] == "REFERENCE")
            self.assertNotIn(word["observation_id"], ocr_capability["original_observation_ids"])
            self.assertIn("HELLO", final["reading_alternatives"]["REFERENCE"])
            self.assertTrue(any(p["reference_observation_id"] == word["observation_id"] and
                                p["target_observation_id"] == "new-TARGET" for p in final["candidate_pairs"]))
            self.assertTrue(any(r["category"] == "ONE_SIDE_MISSING" for r in calls))
            self.assertEqual(data["evidence"], original)
            self.assertTrue(all(h["status"] == "REVIEW" for h in result["hypotheses"]))
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                LocalNativePDF(frames, {"REFERENCE": paths["TARGET"], "TARGET": paths["REFERENCE"]},
                               alignment, mask)

    def test_geometry_candidate_triggers_ocr_without_raster_evidence(self):
        data = bundle([evidence("geometry-only", "L", [5, 5, 40, 35])])
        cv2.line(data["aligned_reference"], (8, 15), (35, 15), (0, 0, 0), 1)
        cv2.line(data["target_image"], (8, 20), (35, 20), (0, 0, 0), 1)
        calls = []

        def observer(request):
            calls.append(request)
            return {"coverage_status": "FULL", "observations": []}

        result = run_cooperative_fusion(data, {"geometry": LocalGeometry(data), "ocr": observer},
                                        CooperativeSettings(max_rounds=1, max_ocr_calls=2,
                                                            max_spatial_sites=1))
        final = result["hypotheses"][-1]
        self.assertTrue(any(x.get("source") == "FRESH_LOCAL_LSD_AND_OTSU_REGIONS"
                            for x in final["local_physical_observations"]))
        self.assertEqual({r["role"] for r in calls}, {"REFERENCE", "TARGET"})
        self.assertTrue(all(r["category"] == "PHYSICAL_WITHOUT_OCR" for r in calls))
        self.assertEqual(final["status"], "REVIEW")

    def test_native_and_geometry_lines_are_linked_as_candidates(self):
        data = bundle([evidence("physical", "R", [5, 5, 30, 30])])
        segment = [[8., 10.], [25., 10.]]

        def geometry(req):
            return {"coverage_status": "FULL", "observation": {
                "observation_id": "geometry-1", "source": "FRESH_LOCAL_LSD_AND_OTSU_REGIONS",
                "comparison_bbox": req["comparison_bbox"], "truncated": False,
                "counts": {role: {"valid_features": 1} for role in ("REFERENCE", "TARGET")},
                "features": {role: [{"kind": "LINE_SEGMENT", "feature_id": "line-" + role,
                                     "points_comparison": segment}] for role in ("REFERENCE", "TARGET")},
                "lineage": {"source_hashes": data["source_hashes"], "transform_id": "r2t"}}}

        def native(req):
            role = req["role"]
            return {"coverage_status": "FULL", "observations": [], "observation": {
                "observation_id": "native-" + role, "source": "FRESH_NATIVE_PDF_PATHS",
                "role": role, "comparison_bbox": req["comparison_bbox"], "truncated": False,
                "vector_count": 1, "word_count": 0,
                "vector_primitives": [{"observation_id": "path-" + role, "primitive_type": "l",
                                       "comparison_clipped_segments": [[[10., 10.], [22., 10.]]]}],
                "lineage": {"source_sha256": data["source_hashes"][role], "frame_id": req["frame_id"],
                            "request_id": req["request_id"], "transform_id": "r2t"}}}

        result = run_cooperative_fusion(data, {"geometry": geometry, "native_pdf": native},
                                        CooperativeSettings(max_rounds=0, max_spatial_sites=1))
        links = result["hypotheses"][-1]["native_geometry_links"]
        self.assertEqual({x["role"] for x in links}, {"REFERENCE", "TARGET"})
        self.assertTrue(all(x["relation"] == "CANDIDATE_NOT_VISIBILITY_OR_CHANGE_PROOF" for x in links))
        self.assertTrue(any("native_geometry_links" in t["changed_fields"]
                            for t in result["decision_revisions"]))

    def test_fragment_reconstruction_retains_competing_and_crossing_alternatives(self):
        geometry = [{"feature_id": "g", "points_comparison": [[0, 0], [20, 0]]}]
        def line(identifier, a, b):
            return {"observation_id": identifier, "comparison_clipped_segments": [[a, b]]}
        native = [line("a", [0, 1], [10, 1]), line("b", [20, 1], [10, 1]),
                  line("cross", [5, -4], [5, 4])]
        group = {"native_primitive_ids": ["cross", "b", "a"], "geometry_feature_ids": ["g"]}
        reconstructed = reconstruct_line_association(group, native, geometry)
        pairs = {p["native_primitive_id"]: p for p in reconstructed["pair_alternatives"]}
        self.assertEqual(set(pairs), {"a", "b", "cross"})
        self.assertEqual(pairs["cross"]["geometric_relation"], "UNRESOLVED_ALTERNATIVE")
        self.assertIn("ANGLE_EXCEEDS_EXPERIMENTAL_TOLERANCE", pairs["cross"]["reason_codes"])
        summary = reconstructed["geometry_summaries"][0]
        self.assertEqual(summary["arrangement"], "SPLIT_SUPPORT_CANDIDATE")
        self.assertAlmostEqual(summary["geometry_coverage_fraction"], 1.)
        self.assertEqual(reconstructed["status"], "REVIEW")
        native.append(line("parallel", [0, -1], [20, -1]))
        group["native_primitive_ids"].append("parallel")
        summary = reconstruct_line_association(group, native, geometry)["geometry_summaries"][0]
        self.assertEqual(summary["arrangement"], "COMPETING_OR_OVERLAPPING_SUPPORT")
        self.assertEqual(set(summary["compatible_native_primitive_ids"]), {"a", "b", "parallel"})

    def test_fragment_partial_and_offset_are_not_excluded(self):
        geometry = [{"feature_id": "g", "points_comparison": [[0, 0], [10, 0]]}]
        native = [{"observation_id": "far", "comparison_clipped_segments": [[[0, 5], [10, 5]]]},
                  {"observation_id": "outside", "comparison_clipped_segments": [[[20, 0], [25, 0]]]}]
        group = {"native_primitive_ids": ["far", "outside"], "geometry_feature_ids": ["g"]}
        result = reconstruct_line_association(group, native, geometry)
        pairs = {p["native_primitive_id"]: p for p in result["pair_alternatives"]}
        self.assertIn("OFFSET_EXCEEDS_EXPERIMENTAL_TOLERANCE", pairs["far"]["reason_codes"])
        self.assertIn("NO_PROJECTED_OVERLAP", pairs["outside"]["reason_codes"])
        self.assertEqual(result["geometry_summaries"][0]["arrangement"], "NO_COMPATIBLE_SUPPORT")
        self.assertEqual(len(result["pair_alternatives"]), 2)

    def test_native_fragment_pairing_recovers_split_candidate_without_confirming_change(self):
        def line(identifier, a, b):
            return {"observation_id": identifier, "primitive_type": "l",
                    "comparison_clipped_segments": [[a, b]]}
        site = {"seed_bbox": [0, 0, 30, 20]}
        reference = {"vector_primitives": [line("r1", [0, 5], [10, 5]),
                                            line("r2", [10, 5], [20, 5])]}
        target = {"vector_primitives": [line("t", [0, 5], [20, 5])]}
        links = _native_fragment_associations(site, reference, target)
        self.assertEqual(len(links), 1)
        self.assertEqual(set(links[0]["reference_primitive_ids"]), {"r1", "r2"})
        self.assertEqual(links[0]["target_primitive_ids"], ["t"])
        self.assertEqual(links[0]["reconstruction"]["geometry_summaries"][0]["arrangement"],
                         "SPLIT_SUPPORT_CANDIDATE")
        self.assertEqual(links[0]["status"], "REVIEW")
        reverse = _native_fragment_associations(site, target, reference)
        summary = reverse[0]["reconstruction"]["native_summaries"][0]
        self.assertEqual(summary["arrangement"], "SPLIT_SUPPORT_CANDIDATE")
        self.assertAlmostEqual(summary["native_coverage_fraction"], 1.)

    def test_native_words_do_not_masquerade_as_ocr(self):
        data = bundle([evidence("physical", "R", [5, 5, 30, 30])])
        def native(req):
            role = req["role"]
            lineage = {"source_sha256": data["source_hashes"][role], "frame_id": req["frame_id"],
                       "request_id": req["request_id"], "transform_id": "r2t",
                       "representation": "PDF_NATIVE_WORD"}
            oid = "word-" + role
            return {"coverage_status": "FULL", "observations": [{
                "observation_id": oid, "role": role, "kind": "READING", "geometry_status": "OBSERVED",
                "native_bbox": [8, 8, 15, 15], "comparison_bbox": [8, 8, 15, 15],
                "raw_text": "A", "detector_observation_id": oid, "lineage": lineage}],
                "observation": {"observation_id": "native-" + role, "source": "FRESH_NATIVE_PDF_PATHS",
                                "role": role, "comparison_bbox": req["comparison_bbox"], "truncated": False,
                                "vector_count": 0, "word_count": 1, "vector_primitives": [], "lineage": lineage}}
        calls = []
        def ocr(req):
            calls.append(req)
            return {"coverage_status": "FULL", "observations": []}
        result = run_cooperative_fusion(data, {"native_pdf": native, "ocr": ocr},
                                        CooperativeSettings(max_rounds=1, max_ocr_calls=2,
                                                            max_spatial_sites=1))
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(r["category"] == "PHYSICAL_WITHOUT_OCR" for r in calls))
        local = [c for c in result["capabilities"] if c["algorithm"] == "LOCAL_OCR"]
        self.assertTrue(all(not c["original_observation_ids"] for c in local))
        self.assertTrue(all(not c["source_ids"] for c in local))

    def test_spatial_budget_failure_and_missing_coverage_preserve_originals(self):
        items = [evidence("g:a", "G0", [5, 5, 12, 12]), evidence("g:b", "G1", [30, 30, 38, 38])]
        data = bundle(items)
        originals = copy.deepcopy(data["evidence"])
        def fail(_):
            raise RuntimeError("geometry unavailable")
        def no_coverage(_):
            raise ObservationNotComparable("not PDF")
        result = run_cooperative_fusion(
            data, {"geometry": fail, "native_pdf": no_coverage},
            CooperativeSettings(max_rounds=0, max_spatial_sites=1))
        statuses = {(r["kind"], r["status"]) for r in result["requests"]}
        self.assertIn(("LOCAL_GEOMETRY", "FAILED"), statuses)
        self.assertIn(("LOCAL_GEOMETRY", "NOT_PROCESSED_LIMIT"), statuses)
        self.assertIn(("LOCAL_NATIVE_PDF", "NOT_COMPARABLE"), statuses)
        self.assertIn(("LOCAL_NATIVE_PDF", "NOT_PROCESSED_LIMIT"), statuses)
        self.assertEqual(data["evidence"], originals)
        self.assertTrue(all(h["status"] == "REVIEW" for h in result["hypotheses"]))


if __name__ == "__main__":
    unittest.main()
