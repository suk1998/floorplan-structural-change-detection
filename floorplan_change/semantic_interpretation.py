"""Evidence-preserving Stage 09 interpretation using the existing FPUE ontology."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
from types import ModuleType
from typing import Any


LOG = logging.getLogger(__name__)
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "ontology" / "schemas" / "fpue_understanding_v0_5.ttl"
SCHEMA_IRI = "https://example.org/fpue/understanding/0.5#"


@dataclass(frozen=True)
class Ontology:
    available: bool
    inventory: dict[str, Any]
    vocabulary: ModuleType | None = None
    rules: ModuleType | None = None
    graph: Any = None
    namespace: Any = None


def load_ontology(path: Path = SCHEMA_PATH) -> Ontology:
    """Parse and validate the actual local schema; expose failure for fallback."""
    try:
        from rdflib import Graph, Namespace, OWL, RDF, URIRef
        from rdflib.exceptions import ParserError
        from rdflib.plugins.parsers.notation3 import BadSyntax
        from ontology import rules, vocabulary
    except ImportError as exc:
        LOG.warning("Ontology dependencies unavailable: %s", exc)
        return Ontology(False, {"status": "UNAVAILABLE", "error": f"{type(exc).__name__}: {exc}"})
    try:
        raw = path.read_bytes()
        graph = Graph().parse(data=raw.decode("utf-8"), format="turtle")
        ns = Namespace(SCHEMA_IRI)
        ontology_id = URIRef(SCHEMA_IRI)
        if (ontology_id, RDF.type, OWL.Ontology) not in graph:
            raise ValueError("Expected FPUE ontology identifier is missing.")
        version = graph.value(ontology_id, OWL.versionInfo)
        contract_literal = graph.value(ontology_id, ns.applicationContractJSON)
        contract_hash = graph.value(ontology_id, ns.applicationContractSHA256)
        if version is None or contract_literal is None or contract_hash is None:
            raise ValueError("Ontology version or application contract is missing.")
        contract = json.loads(str(contract_literal))
        digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if digest != str(contract_hash) or contract.get("ontology_iri") != SCHEMA_IRI:
            raise ValueError("Ontology application contract digest or identifier does not match.")
        if contract.get("schema_version") != str(version):
            raise ValueError("Ontology version disagrees with its application contract.")
        classes = sorted(str(v) for v in graph.subjects(RDF.type, OWL.Class) if str(v).startswith(SCHEMA_IRI))
        attributes = sorted(str(v) for v in graph.subjects(RDF.type, OWL.DatatypeProperty))
        relations = sorted(str(v) for v in graph.subjects(RDF.type, OWL.ObjectProperty))
        space_terms = sorted(str(v) for v in graph.subjects(RDF.type, ns.SpaceTerm))
        families = sorted(str(v) for v in graph.subjects(RDF.type, ns.CodeFamilyConcept))
        initial_catalog = ns.InitialOpeningGlossary
        expected_entries = {row[0]: row for row in vocabulary.BASE_ELEMENT_CODES}
        catalog_entries = {}
        for entry in graph.subjects(RDF.type, ns.CatalogEntry):
            if graph.value(entry, ns.inCatalog) != initial_catalog:
                continue
            code = graph.value(entry, ns.typeCode)
            if code is None:
                raise ValueError(f"Initial glossary entry lacks a type code: {entry}")
            code = str(code)
            if code in catalog_entries:
                raise ValueError(f"Duplicate initial glossary code: {code}")
            catalog_entries[code] = entry
        if set(catalog_entries) != set(expected_entries):
            raise ValueError("Initial glossary catalog entries do not match the supported code set.")
        for code, (_, category, name, material, function) in expected_entries.items():
            entry = catalog_entries[code]
            family_code, type_number = code.split("/", 1)
            family = graph.value(entry, ns.entryFamily)
            entity_type = graph.value(entry, ns.declaredEntityType)
            entity_class = graph.value(entity_type, ns.denotesClass) if entity_type else None
            entry_material = graph.value(entry, ns.declaredMaterial)
            entry_function = graph.value(entry, ns.declaredFunction)
            catalog_name = graph.value(entry, ns.catalogTypeName)
            catalog = graph.value(entry, ns.inCatalog)
            material_name = str(entry_material).rsplit("#", 1)[-1] if entry_material else None
            if material_name and material_name.startswith("MaterialConcept_"):
                material_name = material_name[len("MaterialConcept_"):]
            if (family is None or str(graph.value(family, ns.codeFamily)) != family_code or
                    str(graph.value(entry, ns.entryTypeNumber)) != type_number or
                    entity_class is None or str(entity_class).rsplit("#", 1)[-1] != category or
                    str(catalog_name) != name or
                    material_name != material or
                    (str(entry_function) if entry_function else None) != function or
                    str(graph.value(catalog, ns.catalogOrigin)) != "USER_INITIAL_GLOSSARY"):
                raise ValueError(f"Initial glossary entry is inconsistent with its supported definition: {code}")
        inventory = {
            "status": "LOADED", "schema_path": str(path), "schema_id": SCHEMA_IRI,
            "schema_version": str(version), "schema_sha256": hashlib.sha256(raw).hexdigest(),
            "triple_count": len(graph), "classes": classes, "datatype_properties": attributes,
            "object_properties": relations, "space_terms": space_terms, "code_families": families,
            "catalog_entry_codes": sorted(catalog_entries),
            "application_contract_sha256": digest, "contract_version": contract["version"],
            "relation_contracts": contract["relation_contracts"],
            "vocabulary_sha256": hashlib.sha256(Path(vocabulary.__file__).read_bytes()).hexdigest(),
            "vocabulary_digest": vocabulary.vocabulary_digest(),
            "element_codes": list(vocabulary.BASE_ELEMENT_CODES),
            "rules_sha256": hashlib.sha256(Path(rules.__file__).read_bytes()).hexdigest(),
            "rule_version": rules.RULE_VERSION, "rule_digest": rules.rule_digest(),
            "rules": rules.RULES, "executable_rule_interface": "ontology.rules.validate_signature",
            "rule_interface_scope": "TYPE_SIGNATURE_ONLY; REQUIRED_EVIDENCE_IS_NOT_CHECKED_BY_EXISTING_FUNCTION",
            "rules_declared_ontology_iri": rules.ONTOLOGY_IRI,
            "rule_schema_iri_match": rules.ONTOLOGY_IRI == SCHEMA_IRI,
            "iri_mapping": "LOCAL_CLASS_NAMES_ONLY; DISTINCT_NAMESPACES_ARE_NOT_EQUIVALENT",
            "not_available": ["OWL_REASONING", "AUTOMATIC_OBSERVED_RELATIONS", "AUTOMATIC_CHANGE_RULES"],
        }
        return Ontology(True, inventory, vocabulary, rules, graph, ns)
    except (OSError, UnicodeError, ParserError, BadSyntax, ValueError, KeyError) as exc:
        LOG.warning("Ontology loading failed: %s", exc)
        return Ontology(False, {"status": "UNAVAILABLE", "schema_path": str(path),
                                "error": f"{type(exc).__name__}: {exc}"})


def normalize_observed_text(text: str) -> str:
    """Only remove outer whitespace and unambiguous numeric grouping commas."""
    value = text.strip()
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        return value.replace(",", "")
    return value


def suspicious_pattern(text: str) -> bool:
    value = "".join(text.split())
    return len(value) >= 4 and len(set(value)) == 1 and not value[0].isalnum()


def build_index(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Index original OCR and re-recognition evidence without altering sources."""
    by_id = {}
    raw = {}
    rereads: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in evidence:
        eid = item["evidence_id"]
        if eid in by_id:
            raise ValueError(f"Duplicate evidence ID: {eid}")
        by_id[eid] = item
        if item["source_algorithm"] in ("ppocrv5", "ppocrv6"):
            obs = item["observations"]["raw_observation"]
            if obs["observation_id"] in raw:
                raise ValueError("Duplicate raw OCR observation ID.")
            if (obs["frame_role"] not in ("REFERENCE", "TARGET") or
                    obs["frame_id"] != item[obs["frame_role"].lower() + "_frame_id"] or
                    obs["observation_id"] not in item["source_observation_ids"]):
                raise ValueError("Raw OCR frame or source lineage is inconsistent.")
            raw[obs["observation_id"]] = (eid, obs)
        elif item["source_algorithm"] == "PP_REOBSERVATION":
            rereads[item["source_observation_ids"][0]].append(item)
    return {"by_id": by_id, "raw": raw, "rereads": rereads}


def _raw_reading(eid: str, obs: dict[str, Any]) -> dict[str, Any]:
    return {"evidence_id": eid, "observation_id": obs["observation_id"],
            "role": obs["frame_role"], "frame_id": obs["frame_id"],
            "raw_text": obs["raw_text"], "source": obs["engine_id"],
            "geometry": {"status": "OBSERVED", "bbox": obs["native_bbox_xyxy_edge"],
                         "coordinate_id": obs["coordinate_id"]}}


def _event_readings(event: dict[str, Any], index: dict[str, Any]) -> list[dict[str, Any]]:
    readings = []
    for eid in event["source_evidence_ids"]:
        item = index["by_id"][eid]
        algorithm, data = item["source_algorithm"], item["observations"]
        if algorithm == "V3":
            native = data["native_candidate"]
            role = native["native_role"]
            if role not in ("REFERENCE", "TARGET") or native["native_word_id"] not in item["source_observation_ids"]:
                raise ValueError("V3 native text has inconsistent lineage.")
            geo = item[role.lower() + "_geometry"]
            if geo["status"] != "OBSERVED":
                raise ValueError("V3 native text is not an observed location.")
            readings.append({"evidence_id": eid, "observation_id": native["native_word_id"],
                             "role": role, "frame_id": geo["frame_id"], "raw_text": native["native_text"],
                             "source": "NATIVE_PDF_TEXT", "geometry": deepcopy(geo)})
            opposite = native["opposite_ocr_id"]
            if opposite not in index["raw"] or opposite not in item["source_observation_ids"]:
                raise ValueError(f"V3 refers to unknown OCR observation: {opposite}")
            ocr_eid, obs = index["raw"][opposite]
            if obs["frame_role"] == role or obs["raw_text"] != native["opposite_ocr_text"]:
                raise ValueError("V3 opposite OCR does not match its source observation.")
            readings.append(_raw_reading(ocr_eid, obs))
        elif algorithm in ("T1", "T2-A", "T2-B", "T2-C"):
            for oid in item["source_observation_ids"]:
                if oid not in index["raw"]:
                    raise ValueError(f"Unknown OCR observation: {oid}")
                ocr_eid, obs = index["raw"][oid]
                readings.append(_raw_reading(ocr_eid, obs))
        for reread in index["rereads"].get(eid, []):
            data = reread["observations"]
            if data["input_role"] not in ("REFERENCE_ALIGNED", "TARGET"):
                raise ValueError(f"Unknown reobservation input role: {data['input_role']}")
            role = "REFERENCE" if data["input_role"] == "REFERENCE_ALIGNED" else "TARGET"
            frame_id = item[role.lower() + "_frame_id"]
            readings.append({"evidence_id": reread["evidence_id"], "observation_id": None,
                             "role": role, "frame_id": frame_id, "source": data["engine"],
                             "raw_text": data["recognition"]["raw_text"],
                             "geometry": {"status": "INPUT_CROP_NOT_DETECTION",
                                          "frame_id": reread["comparison_geometry"]["frame_id"],
                                          "bbox": reread["comparison_geometry"]["bbox"],
                                          "coordinate_id": reread["comparison_geometry"]["coordinate_id"],
                                          "transform_id": reread["transform_id"],
                                          "input_role": data["input_role"]}})
    return readings


def _mapping(ontology: Ontology, reading: dict[str, Any]) -> dict[str, Any] | None:
    if not ontology.available or not reading["raw_text"] or suspicious_pattern(reading["raw_text"]):
        return None
    from rdflib import RDF
    graph, ns, vocab = ontology.graph, ontology.namespace, ontology.vocabulary
    assert vocab is not None
    text = reading["raw_text"]
    term = vocab.resolve_space_term(text)
    if term:
        for uri in graph.subjects(RDF.type, ns.SpaceTerm):
            if str(graph.value(uri, ns.canonicalLabel)) == term[0]:
                space_type = ns["SpaceType_" + term[1]]
                if (space_type, RDF.type, ns.SpaceType) in graph:
                    return {"kind": "SPACE_TERM_CANDIDATE", "term_uri": str(uri),
                            "attribute_uri": str(ns.canonicalLabel), "type_uri": str(space_type),
                            "canonical_label": term[0], "type_name": term[1],
                            "meaning": "VOCABULARY_LABEL_CANDIDATE_NOT_SPACE_MEMBERSHIP"}
    normalized_code = re.sub(r"\s+", "", text).upper()
    for entry in graph.subjects(RDF.type, ns.CatalogEntry):
        if str(graph.value(entry, ns.typeCode) or "").upper() != normalized_code:
            continue
        catalog = graph.value(entry, ns.inCatalog)
        if str(graph.value(catalog, ns.catalogOrigin) or "") != "USER_INITIAL_GLOSSARY":
            continue
        family = graph.value(entry, ns.entryFamily)
        entity_type = graph.value(entry, ns.declaredEntityType)
        entity_class = graph.value(entity_type, ns.denotesClass) if entity_type else None
        if family is None or entity_type is None or entity_class is None:
            raise ValueError(f"Schema catalog entry lacks typed meaning: {entry}")
        code = str(graph.value(entry, ns.typeCode))
        family_code = str(graph.value(family, ns.codeFamily))
        type_number = str(graph.value(entry, ns.entryTypeNumber))
        return {"kind": "INITIAL_GLOSSARY_CODE_CANDIDATE", "code": code,
                "catalog_entry_uri": str(entry), "catalog_uri": str(catalog),
                "catalog_origin": str(graph.value(catalog, ns.catalogOrigin)),
                "catalog_scope": str(graph.value(catalog, ns.catalogScope)),
                "family_uri": str(family), "attribute_uri": str(ns.typeCode),
                "entity_type_uri": str(entity_type), "candidate_class_uri": str(entity_class),
                "type_number": type_number,
                "type_designation_hypothesis": {
                    "class_uri": str(ns.TypeDesignationHypothesis),
                    "observed_family": family_code,
                    "observed_type_number": type_number,
                    "canonical_type_code": code,
                    "reading_state": "COMPLETE",
                    "reading_state_attribute_uri": str(ns.readingState),
                    "designation_entry_uri": str(entry),
                },
                "glossary_category": str(entity_class).rsplit("#", 1)[-1],
                "glossary_name": str(graph.value(entry, ns.catalogTypeName)),
                "meaning": "INITIAL_GLOSSARY_NOT_PROJECT_DEFINITION_OR_PHYSICAL_ELEMENT"}
    return None


def run_relation_rule(ontology: Ontology, kind: str, source_type: str, target_type: str,
                      source: dict[str, Any], relation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call the existing signature rule, then require explicit same-frame evidence."""
    trace = {"rule_id": kind, "rule_version": ontology.inventory.get("rule_version"),
             "rule_namespace": ontology.inventory.get("rules_declared_ontology_iri"),
             "source_type": source_type, "target_type": target_type,
             "source_observation_id": source.get("observation_id"),
             "source_evidence_id": source.get("evidence_id"), "frame_id": source.get("frame_id")}
    if not ontology.available:
        return {**trace, "signature": "NOT_EXECUTED", "status": "UNAVAILABLE",
                "reason": ontology.inventory.get("error")}
    assert ontology.rules is not None
    try:
        ontology.rules.validate_signature(kind, source_type, target_type)
    except ValueError as exc:
        return {**trace, "signature": "INVALID", "status": "CONFLICT", "reason": str(exc)}
    if kind != "LabelAssociation":
        return {**trace, "signature": "VALID", "status": "DEFERRED",
                "reason": "EVIDENCE_ADAPTER_NOT_IMPLEMENTED_FOR_RULE"}
    if not relation:
        return {**trace, "signature": "VALID", "status": "DEFERRED",
                "reason": "GROUNDED_REFERENT_AND_ASSOCIATION_NOT_OBSERVED"}
    if (relation.get("kind") != kind or relation.get("status") != "OBSERVED" or
            relation.get("frame_id") != source.get("frame_id") or
            relation.get("target_frame_id") != source.get("frame_id") or
            relation.get("target_geometry_status") != "OBSERVED" or
            relation.get("source_observation_id") != source.get("observation_id") or
            relation.get("method") not in ("INTERIOR_SEED", "EXPLICIT_SYMBOL_ASSOCIATION") or
            not relation.get("target_observation_id") or not relation.get("support_evidence_ids")):
        return {**trace, "signature": "VALID", "status": "DEFERRED",
                "reason": "MISSING_SAME_FRAME_OBSERVED_ASSOCIATION"}
    return {**trace, "signature": "VALID", "status": "APPLIED",
            "relation_observation": deepcopy(relation),
            "schema_relation_class_uri": str(ontology.namespace.LabelAssociationHypothesis),
            "schema_source_property_uri": str(ontology.namespace.relationSource),
            "schema_target_property_uri": str(ontology.namespace.relationTarget),
            "interpretation": "OBSERVED_ASSOCIATION_NOT_CHANGE_OR_ENTITY_IDENTITY"}


def _side_state(readings: list[dict[str, Any]], role: str, ontology: Ontology) -> dict[str, Any] | None:
    values = [deepcopy(r) for r in readings if r["role"] == role]
    if not values:
        return None
    for value in values:
        value["normalized_text"] = normalize_observed_text(value["raw_text"])
        value["pattern_status"] = ("NON_TEXT_PATTERN_SUSPECTED" if suspicious_pattern(value["raw_text"])
                                   else "NOT_CLASSIFIED_AS_PATTERN")
        value["ontology_mapping"] = _mapping(ontology, value)
    usable = {v["normalized_text"] for v in values
              if v["normalized_text"] and v["pattern_status"] != "NON_TEXT_PATTERN_SUSPECTED"}
    detected = {v["normalized_text"] for v in values if v["geometry"]["status"] == "OBSERVED" and
                v["normalized_text"] and v["pattern_status"] != "NON_TEXT_PATTERN_SUSPECTED"}
    status = ("CONFLICT" if len(usable) > 1 else "OBSERVED" if detected else
              "CROP_RECOGNITION_ONLY" if usable else "UNAVAILABLE")
    return {"role": role, "observations": values,
            "unique_value": next(iter(detected)) if status == "OBSERVED" else None, "status": status}


def _valid_bbox(box: Any) -> bool:
    return (isinstance(box, (list, tuple)) and len(box) == 4 and
            all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in box) and
            all(value == value and abs(value) != float("inf") for value in box) and
            box[2] > box[0] and box[3] > box[1])


def _bbox_intersection_fraction(first: list[float], second: list[float]) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    area = max((second[2] - second[0]) * (second[3] - second[1]), 1.0)
    return width * height / area


def _bbox_iou(first: list[float], second: list[float]) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(first_area + second_area - intersection, 1.0)


def _stacked_code_candidates(index: dict[str, Any], ontology: Ontology) -> list[dict[str, Any]]:
    if not ontology.available:
        return []
    from floorplan_change.text_observation import compose_stacked_code_candidates

    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for observation_id, (_, observation) in index["raw"].items():
        role = observation["frame_role"]
        key = (role, observation["frame_id"], observation.get("engine_id", ""),
               observation.get("source_view_id", ""))
        groups[key].append({
            **observation,
            "observation_id": observation_id,
            "normalized_text": normalize_observed_text(observation["raw_text"]),
            "bbox_native_xyxy_edge": observation["native_bbox_xyxy_edge"],
        })

    candidates = []
    for (role, frame_id, _, _), observations in groups.items():
        for candidate in compose_stacked_code_candidates(observations):
            mapping = _mapping(ontology, {"raw_text": candidate["normalized_text"]})
            if not mapping or mapping["kind"] != "INITIAL_GLOSSARY_CODE_CANDIDATE":
                continue
            source_ids = candidate["source_observation_ids"]
            supporting_evidence = sorted({
                index["raw"][observation_id][0] for observation_id in source_ids
            })
            item = {
                **candidate,
                "frame_role": role,
                "frame_id": frame_id,
                "mapping": mapping,
                "source_evidence_ids": supporting_evidence,
                "source_method": "SPATIALLY_COMPOSED_OCR_TOKENS",
            }
            box = item["bbox_native_xyxy_edge"]
            match = next((
                existing for existing in candidates
                if existing["frame_role"] == role and existing["frame_id"] == frame_id and
                existing["normalized_text"] == item["normalized_text"] and
                _bbox_iou(existing["bbox_native_xyxy_edge"], box) >= 0.5
            ), None)
            if match:
                match["source_observation_ids"] = sorted(
                    set(match["source_observation_ids"]) | set(source_ids))
                match["source_evidence_ids"] = sorted(
                    set(match["source_evidence_ids"]) | set(supporting_evidence))
            else:
                candidates.append(item)
    return candidates


def _boxed_space_label_candidates(index: dict[str, Any], ontology: Ontology,
                                  label_frames_by_role: dict[str, list[dict[str, Any]]]
                                  ) -> list[dict[str, Any]]:
    if not ontology.available:
        return []
    frames = []
    for role, role_frames in label_frames_by_role.items():
        if role not in ("REFERENCE", "TARGET"):
            raise ValueError(f"Unknown label-frame role: {role}")
        for frame in role_frames:
            box = frame.get("bbox")
            if (frame.get("frame_role", role) != role or not frame.get("frame_id") or
                    not frame.get("label_frame_observation_id") or not _valid_bbox(box)):
                raise ValueError("Malformed vector label-frame observation.")
            frames.append({**frame, "frame_role": role})

    candidates: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for observation_id, (evidence_id, observation) in index["raw"].items():
        role = observation["frame_role"]
        mapping = _mapping(ontology, {"raw_text": observation["raw_text"]})
        if not mapping or mapping["kind"] != "SPACE_TERM_CANDIDATE":
            continue
        text_box = observation["native_bbox_xyxy_edge"]
        if not _valid_bbox(text_box):
            continue
        x1, y1, x2, y2 = text_box
        width, height = x2 - x1, y2 - y1
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        for frame in frames:
            if frame["frame_role"] != role or frame["frame_id"] != observation["frame_id"]:
                continue
            a, b, c, d = frame["bbox"]
            tolerance = max(2.0, height * 0.30)
            overlap = (max(0.0, min(c, x2) - max(a, x1)) *
                       max(0.0, min(d, y2) - max(b, y1)) / max(width * height, 1.0))
            if not (a - tolerance <= x1 and b - tolerance <= y1 and
                    c + tolerance >= x2 and d + tolerance >= y2 and
                    a <= center_x <= c and b <= center_y <= d and
                    0.65 <= (d - b) / max(height, 1.0) <= 2.0 and
                    0.55 <= (c - a) * (d - b) / max(width * height, 1.0) <= 3.5 and
                    overlap > 0.55):
                continue
            key = (role, frame["frame_id"], frame["label_frame_observation_id"],
                   mapping["canonical_label"])
            candidate = candidates.setdefault(key, {
                "frame_role": role, "frame_id": frame["frame_id"],
                "coordinate_id": observation["coordinate_id"],
                "canonical_label": mapping["canonical_label"],
                "term_uri": mapping["term_uri"],
                "type_uri": mapping["type_uri"],
                "label_frame_observation_id": frame["label_frame_observation_id"],
                "label_frame_bbox": list(frame["bbox"]),
                "text_bbox": list(text_box),
                "source_observation_ids": set(),
                "source_evidence_ids": set(),
            })
            candidate["source_observation_ids"].add(observation_id)
            candidate["source_evidence_ids"].add(evidence_id)
    return [{
        **candidate,
        "source_observation_ids": sorted(candidate["source_observation_ids"]),
        "source_evidence_ids": sorted(candidate["source_evidence_ids"]),
    } for candidate in candidates.values()]


def _associate_boxed_space(code_candidate: dict[str, Any] | None,
                           label_candidates: list[dict[str, Any]],
                           role: str) -> dict[str, Any]:
    if code_candidate is None:
        return {"role": role, "status": "NO_CODE_CANDIDATE"}
    box = code_candidate["bbox_native_xyxy_edge"]
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    ranked = []
    for label in label_candidates:
        if label["frame_role"] != role or label["frame_id"] != code_candidate["frame_id"]:
            continue
        frame_box = label["label_frame_bbox"]
        label_center = ((frame_box[0] + frame_box[2]) / 2,
                        (frame_box[1] + frame_box[3]) / 2)
        distance = ((center[0] - label_center[0]) ** 2 +
                    (center[1] - label_center[1]) ** 2) ** 0.5
        ranked.append((distance, label))
    ranked.sort(key=lambda pair: pair[0])
    if not ranked:
        return {"role": role, "status": "NO_BOXED_SPACE_LABEL"}
    distance, nearest = ranked[0]
    label_height = nearest["label_frame_bbox"][3] - nearest["label_frame_bbox"][1]
    max_distance = label_height * 8
    margin = ranked[1][0] - distance if len(ranked) > 1 else None
    if distance > max_distance:
        return {"role": role, "status": "TOO_FAR_FROM_BOXED_LABEL",
                "nearest_distance_px": round(distance, 2), "max_distance_px": round(max_distance, 2)}
    if margin is not None and margin < label_height * 2:
        return {"role": role, "status": "AMBIGUOUS_NEAREST_BOXED_LABEL",
                "nearest_distance_px": round(distance, 2), "nearest_margin_px": round(margin, 2)}
    return {
        "role": role, "status": "UNIQUE_NEAREST_BOXED_LABEL_CANDIDATE",
        "canonical_label": nearest["canonical_label"],
        "term_uri": nearest["term_uri"],
        "label_frame_observation_id": nearest["label_frame_observation_id"],
        "label_frame_bbox": nearest["label_frame_bbox"],
        "distance_px": round(distance, 2), "max_distance_px": round(max_distance, 2),
        "nearest_margin_px": round(margin, 2) if margin is not None else None,
        "source_observation_ids": nearest["source_observation_ids"],
        "source_evidence_ids": nearest["source_evidence_ids"],
    }


def _event_side_geometries(event: dict[str, Any], role: str) -> list[dict[str, Any]]:
    return [
        geometry for geometry in event[role.lower() + "_geometry"]
        if geometry.get("status") in ("OBSERVED", "PROJECTED") and _valid_bbox(geometry.get("bbox"))
    ]


def _event_code_candidate(event: dict[str, Any], role: str,
                          candidates: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    matches = []
    for candidate in candidates:
        if candidate["frame_role"] != role:
            continue
        for geometry in _event_side_geometries(event, role):
            if geometry.get("frame_id") != candidate["frame_id"]:
                continue
            score = _bbox_intersection_fraction(
                candidate["bbox_native_xyxy_edge"], geometry["bbox"])
            if score >= 0.6:
                matches.append((score, candidate))
    if not matches:
        return None, "NO_CODE_CANDIDATE"
    matches.sort(key=lambda pair: pair[0], reverse=True)
    best_score = matches[0][0]
    best = [candidate for score, candidate in matches if best_score - score <= 0.15]
    codes = {candidate["normalized_text"] for candidate in best}
    if len(codes) != 1:
        return None, "AMBIGUOUS_CODE_CANDIDATES"
    code = next(iter(codes))
    supporting = [candidate for _, candidate in matches
                  if candidate["normalized_text"] == code]
    selected = dict(supporting[0])
    selected["source_observation_ids"] = sorted({
        observation_id for candidate in supporting
        for observation_id in candidate["source_observation_ids"]
    })
    selected["source_evidence_ids"] = sorted({
        evidence_id for candidate in supporting
        for evidence_id in candidate["source_evidence_ids"]
    })
    selected["event_overlap_fraction"] = round(best_score, 3)
    return selected, "CANDIDATE"


def _event_semantic_grounding(event: dict[str, Any], readings: list[dict[str, Any]],
                              index: dict[str, Any], ontology: Ontology
                              ) -> dict[str, Any]:
    context = index.get("semantic_grounding", {})
    candidates = list(context.get("stacked_code_candidates", []))
    for reading in readings:
        mapping = reading.get("ontology_mapping") or _mapping(ontology, reading)
        geometry = reading.get("geometry", {})
        if (mapping and mapping.get("kind") == "INITIAL_GLOSSARY_CODE_CANDIDATE" and
                geometry.get("status") == "OBSERVED" and _valid_bbox(geometry.get("bbox"))):
            candidates.append({
                "frame_role": reading["role"], "frame_id": reading["frame_id"],
                "bbox_native_xyxy_edge": geometry["bbox"], "normalized_text": mapping["code"],
                "mapping": mapping, "source_method": "DIRECT_OCR_CODE",
                "source_observation_ids": [reading["observation_id"]],
                "source_evidence_ids": [reading["evidence_id"]],
            })
    labels = context.get("boxed_space_label_candidates", [])
    before, before_status = _event_code_candidate(event, "REFERENCE", candidates)
    after, after_status = _event_code_candidate(event, "TARGET", candidates)
    if before is None and after is None:
        return {"status": "UNAVAILABLE", "reason_codes": (
            ["CODE_CANDIDATE_AMBIGUOUS"] if "AMBIGUOUS" in (before_status, after_status) else []
        )}

    before_space = _associate_boxed_space(before, labels, "REFERENCE")
    after_space = _associate_boxed_space(after, labels, "TARGET")
    paired = before is not None and after is not None
    same_room = (paired and
                 before_space.get("status") == "UNIQUE_NEAREST_BOXED_LABEL_CANDIDATE" and
                 after_space.get("status") == "UNIQUE_NEAREST_BOXED_LABEL_CANDIDATE" and
                 before_space["canonical_label"] == after_space["canonical_label"])
    room_name = before_space["canonical_label"] if same_room else None
    all_candidates = [candidate for candidate in (before, after) if candidate is not None]
    source_evidence_ids = sorted({
        evidence_id for candidate in all_candidates
        for evidence_id in candidate["source_evidence_ids"]
    } | {
        evidence_id for association in (before_space, after_space)
        for evidence_id in association.get("source_evidence_ids", [])
    })
    source_observation_ids = sorted({
        observation_id for candidate in all_candidates
        for observation_id in candidate["source_observation_ids"]
    } | {
        observation_id for association in (before_space, after_space)
        for observation_id in association.get("source_observation_ids", [])
    })
    bindings = []
    for role, candidate, association in (
            ("REFERENCE", before, before_space), ("TARGET", after, after_space)):
        if candidate is None:
            continue
        mapping = candidate["mapping"]
        if candidate["source_method"] == "SPATIALLY_COMPOSED_OCR_TOKENS":
            bindings.append({
                **mapping, "mapping_status": "SPATIALLY_COMPOSED_CODE_CANDIDATE",
                "role": role, "frame_id": candidate["frame_id"],
                "geometry": {"status": "OBSERVED", "bbox": candidate["bbox_native_xyxy_edge"]},
                "source_method": candidate["source_method"],
                "source_evidence_ids": candidate["source_evidence_ids"],
                "source_observation_ids": candidate["source_observation_ids"],
            })
        if association.get("status") == "UNIQUE_NEAREST_BOXED_LABEL_CANDIDATE":
            bindings.append({
                "class_uri": str(ontology.namespace.BoxedSpaceLabelObservation),
                "label_frame_class_uri": str(ontology.namespace.LabelFrameObservation),
                "candidate_space_term_uri": association["term_uri"],
                "canonical_label": association["canonical_label"],
                "mapping_status": "PROXIMITY_TO_BOXED_LABEL_CANDIDATE_NOT_SPACE_MEMBERSHIP",
                "role": role, "frame_id": candidate["frame_id"],
                "geometry": {"status": "OBSERVED", "bbox": association["label_frame_bbox"]},
                "label_frame_observation_id": association["label_frame_observation_id"],
                "source_evidence_ids": association["source_evidence_ids"],
                "source_observation_ids": association["source_observation_ids"],
                "distance_px": association["distance_px"],
                "nearest_margin_px": association["nearest_margin_px"],
            })
    reason_codes = [
        "SPATIALLY_COMPOSED_CODE_CANDIDATE"
        if any(candidate["source_method"] == "SPATIALLY_COMPOSED_OCR_TOKENS"
               for candidate in all_candidates)
        else "DIRECT_CODE_CANDIDATE_CONNECTED_TO_EVENT"
    ]
    if not paired:
        reason_codes.append("OPPOSITE_SIDE_CODE_CANDIDATE_UNAVAILABLE")
    if paired and before["normalized_text"] != after["normalized_text"]:
        reason_codes.append("CODE_READING_DIFFERENCE_CANDIDATE")
    if paired and not same_room:
        reason_codes.append("SPACE_ASSOCIATION_UNVERIFIED")
    return {
        "status": "PAIRED_CANDIDATES" if paired else "ONE_SIDE_CANDIDATE",
        "before": before, "after": after,
        "before_space_association": before_space,
        "after_space_association": after_space,
        "room_name": room_name,
        "room_name_status": "UNIQUE_NEAREST_BOXED_LABEL_CANDIDATE" if room_name else "UNVERIFIED",
        "code_reading_difference_candidate": (
            paired and before["normalized_text"] != after["normalized_text"]),
        "source_evidence_ids": source_evidence_ids,
        "source_observation_ids": source_observation_ids,
        "ontology_bindings": bindings,
        "reason_codes": reason_codes,
    }


def interpret_event(event: dict[str, Any], index: dict[str, Any], ontology: Ontology,
                    *, relation_observations: tuple[dict[str, Any], ...] = (),
                    prior_decisions: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    """Return a separate sidecar; never modify the original event or evidence."""
    if not event["source_evidence_ids"] or any(eid not in index["by_id"] for eid in event["source_evidence_ids"]):
        raise ValueError(f"Event has missing evidence: {event['event_id']}")
    readings = _event_readings(event, index)
    semantic_grounding = _event_semantic_grounding(event, readings, index, ontology)
    before = _side_state(readings, "REFERENCE", ontology)
    after = _side_state(readings, "TARGET", ontology)
    trace, bindings, relations = [], [], []
    for state in (before, after):
        if state is None:
            continue
        for reading in state["observations"]:
            mapping = reading["ontology_mapping"]
            if reading["geometry"]["status"] == "OBSERVED" and ontology.available:
                bindings.append({"class_uri": str(ontology.namespace.TextRegion),
                                 "mapping_status": "OBSERVED_TEXT_REGION_NOT_OBJECT",
                                 "role": reading["role"], "frame_id": reading["frame_id"],
                                 "geometry": deepcopy(reading["geometry"]),
                                 "evidence_id": reading["evidence_id"],
                                 "observation_id": reading["observation_id"]})
            if not mapping:
                continue
            bindings.append({**mapping, "role": reading["role"], "frame_id": reading["frame_id"],
                             "geometry": deepcopy(reading["geometry"]), "evidence_id": reading["evidence_id"],
                             "observation_id": reading["observation_id"], "mapping_status": "CANDIDATE"})
            if mapping["kind"] == "SPACE_TERM_CANDIDATE" and reading["geometry"]["status"] == "OBSERVED":
                matching = [r for r in relation_observations
                            if r.get("source_observation_id") == reading["observation_id"]]
                if len(matching) > 1:
                    raise ValueError("Ambiguous relation observations require explicit separate handling.")
                relation = matching[0] if matching else None
                if relation is not None:
                    support_ids = relation.get("support_evidence_ids", [])
                    if not set(support_ids) <= set(index["by_id"]):
                        raise ValueError("Relation refers to unknown evidence.")
                    if not any(index["by_id"][eid]["observations"].get("observed_relation") == relation and
                               {reading["observation_id"], relation.get("target_observation_id")} <=
                               set(index["by_id"][eid]["source_observation_ids"]) and
                               index["by_id"][eid][reading["role"].lower() + "_frame_id"] == reading["frame_id"] and
                               index["by_id"][eid][reading["role"].lower() + "_geometry"]["status"] == "OBSERVED"
                               for eid in support_ids):
                        raise ValueError("Relation must be an actual observed relation in its source evidence.")
                decision = run_relation_rule(ontology, "LabelAssociation", "TextRegion", "Space", reading, relation)
                trace.append(decision)
                if decision["status"] == "APPLIED":
                    relations.append(decision)
    conflict = any(state and state["status"] == "CONFLICT" for state in (before, after))
    conflict = conflict or any(d.get("physical", {}).get("recognition_conflict") for d in prior_decisions)
    original_status = event["verification_status"]
    if original_status not in ("REVIEW", "CONFIRMED", "EXCLUDED", "NOT_COMPARABLE"):
        raise ValueError(f"Unknown verification status: {original_status}")
    identity = event.get("correspondence_status", "UNVERIFIED")
    values = [s["unique_value"] if s and not conflict else None for s in (before, after)]
    bindings.extend(semantic_grounding.get("ontology_bindings", []))
    mappings = [b for b in bindings if b.get("mapping_status") in
                ("CANDIDATE", "SPATIALLY_COMPOSED_CODE_CANDIDATE",
                 "PROXIMITY_TO_BOXED_LABEL_CANDIDATE_NOT_SPACE_MEMBERSHIP")]
    if not ontology.available:
        ontology_status = "UNAVAILABLE"
    elif not readings:
        ontology_status = "UNAVAILABLE"
    elif conflict and mappings:
        ontology_status = "AMBIGUOUS"
    elif mappings:
        ontology_status = "PARTIAL"
    else:
        ontology_status = "UNMAPPED"
    reason_codes = []
    if not ontology.available:
        reason_codes.append("ONTOLOGY_UNAVAILABLE")
    if conflict:
        reason_codes.append("READING_CONFLICT")
    if before is None or after is None:
        reason_codes.append("ONE_SIDE_NOT_OBSERVED")
    if any(v["geometry"]["status"] == "INPUT_CROP_NOT_DETECTION"
           for state in (before, after) if state for v in state["observations"]):
        reason_codes.append("RECOGNITION_INPUT_CROP_NOT_DETECTION")
    if identity not in ("VERIFIED_SAME_OBJECT", "SAME_ENTITY_SUPPORTED"):
        reason_codes.append("IDENTITY_NOT_VERIFIED")
    if any(v["pattern_status"] == "NON_TEXT_PATTERN_SUSPECTED"
           for state in (before, after) if state for v in state["observations"]):
        reason_codes.append("NON_TEXT_PATTERN_SUSPECTED")
    if trace and not relations:
        reason_codes.append("SPACE_RELATION_NOT_GROUNDED")
    semantic_type = "UNKNOWN_CHANGE"
    if (not conflict and identity in ("VERIFIED_SAME_OBJECT", "SAME_ENTITY_SUPPORTED") and
            all(values) and values[0] != values[1]):
        numeric = all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value) for value in values)
        semantic_type = "NUMERIC_CHANGED" if numeric else "TEXT_CHANGED"
    if conflict:
        level = "AMBIGUOUS"
    elif before and after and identity not in ("VERIFIED_SAME_OBJECT", "SAME_ENTITY_SUPPORTED"):
        level = "AMBIGUOUS"
    elif readings:
        level = "SUPPORTED" if semantic_type != "UNKNOWN_CHANGE" else "PARTIAL"
    else:
        level = "UNAVAILABLE"
    if original_status == "NOT_COMPARABLE":
        description = "해당 영역은 비교할 수 없습니다. 변경 여부를 판단하지 않았습니다."
    elif original_status == "EXCLUDED":
        description = "이 후보는 기존 검증에서 제외되었습니다."
    elif conflict:
        description = "문자 판독이 충돌하여 내용을 확정할 수 없습니다. 기존 변경 근거는 유지됩니다."
    elif semantic_type != "UNKNOWN_CHANGE":
        subject = "수치 표기" if semantic_type == "NUMERIC_CHANGED" else "문자 표기"
        suffix = "변경이 확인되었습니다." if original_status == "CONFIRMED" else "변경 후보입니다. (미검증)"
        description = f"{subject} ‘{values[0]}’ → ‘{values[1]}’ {suffix}"
    elif before and after and values[0] and values[1]:
        description = f"Reference에서 ‘{values[0]}’, Target에서 ‘{values[1]}’이 관측되었습니다."
        description += (" 동일 대상 여부는 미검증입니다." if identity not in
                        ("VERIFIED_SAME_OBJECT", "SAME_ENTITY_SUPPORTED") else
                        " 관측값만으로 변경 내용을 판단하지 않았습니다.")
    elif values[0] or values[1]:
        role = "Reference" if values[0] else "Target"
        value = values[0] or values[1]
        description = f"{role}에서 ‘{value}’이 관측되었습니다. 반대쪽 판독 부족은 추가 또는 삭제의 증거가 아닙니다."
    elif original_status == "CONFIRMED":
        description = "시각적 변경은 확인되었지만 변경 내용은 해석되지 않았습니다."
    else:
        description = "해당 영역에서 변경 가능성이 감지되었습니다. 상세 내용은 미검증입니다."
    if original_status == "CONFIRMED" and (conflict or values[0] or values[1]) and semantic_type == "UNKNOWN_CHANGE":
        description = "시각적 변경은 확인되었습니다. " + description
    if (not conflict and original_status not in ("EXCLUDED", "NOT_COMPARABLE") and
            semantic_grounding.get("status") in (
                "PAIRED_CANDIDATES", "ONE_SIDE_CANDIDATE")):
        semantic_type = "UNKNOWN_CHANGE"
        if level != "AMBIGUOUS":
            level = "PARTIAL"
        candidate_before = semantic_grounding.get("before")
        candidate_after = semantic_grounding.get("after")
        if candidate_before and candidate_after:
            values = [candidate_before["normalized_text"], candidate_after["normalized_text"]]
            description = _code_candidate_description(semantic_grounding, identity)
        else:
            candidate = candidate_before or candidate_after
            role = "Reference" if candidate_before else "Target"
            category = candidate["mapping"].get("glossary_category")
            subject = {"Door": "문", "FireDoor": "방화문", "Window": "창호",
                       "Grille": "그릴"}.get(category, "심볼")
            place = (semantic_grounding["room_name"] + " 인근의 "
                     if semantic_grounding.get("room_name") else "")
            description = (f"{place}{subject} 코드 후보 ‘{candidate['normalized_text']}’가 "
                           f"{role}에서 관측되었습니다. 반대쪽의 대응 코드를 찾지 못해 "
                           "추가·삭제 또는 변경으로 확정하지 않았습니다.")
    if (mappings and not relations and original_status not in ("NOT_COMPARABLE", "EXCLUDED") and
            semantic_grounding.get("status") not in ("PAIRED_CANDIDATES", "ONE_SIDE_CANDIDATE")):
        description += " 온톨로지 용어 후보가 있으나 공간·객체 연결은 확인되지 않았습니다."
    source_ids = sorted({r["evidence_id"] for r in readings} | set(event["source_evidence_ids"]) |
                        set(semantic_grounding.get("source_evidence_ids", [])) |
                        {eid for r in relations for eid in r["relation_observation"]["support_evidence_ids"]})
    source_observations = sorted({r["observation_id"] for r in readings if r["observation_id"]} |
                                 {oid for eid in event["source_evidence_ids"]
                                  for oid in index["by_id"][eid]["source_observation_ids"]} |
                                 set(semantic_grounding.get("source_observation_ids", [])) |
                                 {r["relation_observation"]["target_observation_id"] for r in relations})
    reason_codes.extend(semantic_grounding.get("reason_codes", []))
    return {
        "event_id": event["event_id"], "original_verification_status": original_status,
        "original_correspondence_status": identity, "interpretation_status": level,
        "element_type": None, "room_name": semantic_grounding.get("room_name"),
        "room_name_status": semantic_grounding.get("room_name_status", "UNVERIFIED"),
        "before_value": values[0], "after_value": values[1],
        "semantic_change_type": semantic_type, "description_ko": description,
        "source_evidence_ids": source_ids, "source_observation_ids": source_observations,
        "reason_codes": sorted(set(reason_codes)), "ontology_status": ontology_status,
        "ontology_schema_id": ontology.inventory.get("schema_id"),
        "ontology_version": ontology.inventory.get("schema_version"),
        "ontology_source_hash": ontology.inventory.get("schema_sha256"),
        "ontology_error": ontology.inventory.get("error"),
        "ontology_bindings": bindings, "rule_trace": trace, "semantic_relations": relations,
        "before_semantic_state": before, "after_semantic_state": after,
        "composed_symbol_candidate": semantic_grounding,
        "prior_decisions": deepcopy(list(prior_decisions)), "alternatives_preserved_in_states": True,
    }


def interpret_events(events: list[dict[str, Any]], evidence: list[dict[str, Any]], ontology: Ontology,
                     *, prior_decisions: tuple[dict[str, Any], ...] = (),
                     relation_observations: tuple[dict[str, Any], ...] = (),
                     label_frames_by_role: dict[str, list[dict[str, Any]]] | None = None
                     ) -> list[dict[str, Any]]:
    index = build_index(evidence)
    index["semantic_grounding"] = {
        "stacked_code_candidates": _stacked_code_candidates(index, ontology),
        "boxed_space_label_candidates": _boxed_space_label_candidates(
            index, ontology, label_frames_by_role or {}),
    }
    decisions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for decision in prior_decisions:
        decisions[decision["source_evidence_id"]].append(decision)
    ids = set()
    output = []
    for event in events:
        if event["event_id"] in ids:
            raise ValueError("Duplicate event ID.")
        ids.add(event["event_id"])
        prior = tuple(d for eid in event["source_evidence_ids"] for d in decisions[eid])
        output.append(interpret_event(event, index, ontology, prior_decisions=prior,
                                      relation_observations=relation_observations))
    return output


def _code_candidate_description(grounding: dict[str, Any], identity: str) -> str:
    before = grounding["before"]["normalized_text"]
    after = grounding["after"]["normalized_text"]
    category = (grounding["before"]["mapping"].get("glossary_category") or
                grounding["after"]["mapping"].get("glossary_category"))
    subject = {"Door": "문", "FireDoor": "방화문", "Window": "창호",
               "Grille": "그릴"}.get(category, "심볼")
    place = grounding.get("room_name")
    prefix = f"{place} 인근의 " if place else ""
    if before == after:
        identity_note = ("동일 대상 대응은 확인되었지만, 이 관측만으로 변경 내용을 판단하지 않습니다."
                         if identity == "VERIFIED_SAME_OBJECT" else
                         "동일 대상 대응은 지지되지만, 이 관측만으로 변경 내용을 판단하지 않습니다."
                         if identity == "SAME_ENTITY_SUPPORTED" else
                         "동일 객체 여부는 미확정입니다.")
        return (f"{prefix}{subject} 코드 후보 ‘{before}’는 Reference와 Target에서 동일하게 읽혀, "
                f"이 Event를 코드 값의 변경으로 설명하지 않습니다. {identity_note}")
    if identity in ("VERIFIED_SAME_OBJECT", "SAME_ENTITY_SUPPORTED"):
        correspondence = ("동일 대상 대응은 확인되었지만, OCR 코드 후보에 따른 변경 해석은 미확정입니다."
                          if identity == "VERIFIED_SAME_OBJECT" else
                          "동일 대상 대응은 지지되지만, OCR 코드 후보에 따른 변경 해석은 미확정입니다.")
    else:
        correspondence = "동일 객체 여부와 코드 변경 해석은 미확정입니다."
    return (f"{prefix}{subject} 코드 후보가 Reference에서 ‘{before}’, Target에서 ‘{after}’로 "
            f"읽혔습니다. {correspondence}")
