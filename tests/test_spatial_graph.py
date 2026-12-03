from dataclasses import replace
import unittest

import numpy as np

from floorplan_change.spatial_graph import (
    AdjacencyEdge,
    BoundarySideClaim,
    ConnectionEdge,
    OpeningNode,
    RelationCoverage,
    RegionMask,
    RegionMembership,
    SpaceCorrespondence,
    SpaceNode,
    SpatialGraph,
    compare_focus_connection,
    derive_boundary_side,
    ground_residual_as_shared,
    subtract_region_masks,
)


def bathroom_graph(role, origin, *, coverage="COMPLETE"):
    def label_evidence(space_id):
        return (f"ocr:{role.lower()}:{space_id}",) if origin == "DRAWING_OBSERVATION" else ()
    if role == "REFERENCE":
        dressing_polygon = ((0, 0), (100, 0), (100, 80), (0, 80))
        bedroom_polygon = ((0, 100), (100, 100), (100, 180), (0, 180))
        bathroom_point = (100, 40)
    else:
        bedroom_polygon = ((200, 0), (300, 0), (300, 100), (200, 100))
        dressing_polygon = ((0, 100), (100, 100), (100, 180), (0, 180))
        bathroom_point = (250, 0)
    geometry = origin == "DRAWING_OBSERVATION"
    spaces = (
        SpaceNode(
            "bedroom-1", "침실1", label_evidence_ids=label_evidence("bedroom-1"),
            polygon_native=bedroom_polygon if geometry else None,
            geometry_status="SUPPORTED" if geometry else "PROPOSED",
            geometry_evidence_ids=("boundary:bedroom:" + role.lower(),) if geometry else (),
        ),
        SpaceNode(
            "dressing-room", "드레스룸", label_evidence_ids=label_evidence("dressing-room"),
            polygon_native=dressing_polygon if geometry else None,
            geometry_status="SUPPORTED" if geometry else "PROPOSED",
            geometry_evidence_ids=("boundary:dressing:" + role.lower(),) if geometry else (),
        ),
        SpaceNode(
            "primary-bathroom", "부부욕실", label_evidence_ids=label_evidence("primary-bathroom"),
            geometry_status="PROPOSED",
        ),
    )
    opening_id = "bathroom-entry:" + role.lower()
    opening_evidence = ("jamb:" + role.lower(),) if geometry else ()
    openings = (
        OpeningNode("open-passage:" + role.lower(), "OPEN_PASSAGE"),
        OpeningNode(
            opening_id, "DOOR", "PD/2",
            point_native=bathroom_point if geometry else None,
            geometry_status="SUPPORTED" if geometry else "PROPOSED",
            geometry_evidence_ids=opening_evidence,
        ),
    )
    boundary_sides = ()
    if geometry:
        side_space_id = "dressing-room" if role == "REFERENCE" else "bedroom-1"
        side_polygon = dressing_polygon if role == "REFERENCE" else bedroom_polygon
        side_observation = derive_boundary_side(
            side_polygon, bathroom_point,
            coordinate_id=role + ":native", opening_coordinate_id=role + ":native",
            space_geometry_status="SUPPORTED", opening_geometry_status="SUPPORTED",
            space_evidence_ids=("boundary:" + side_space_id + ":" + role.lower(),),
            opening_evidence_ids=opening_evidence, max_distance_native_px=2,
        )
        boundary_sides = (BoundarySideClaim(
            side_space_id, side_observation.side, side_observation.status,
            role + ":native", side_observation.evidence_ids,
        ),)
    if role == "REFERENCE":
        bathroom_edge = ConnectionEdge(
            "bathroom-connection", ("dressing-room", "primary-bathroom"),
            opening_id, "PROPOSED" if origin == "MANUAL_REFERENCE" else "SUPPORTED",
            ("hand-authored-graph",) if origin == "MANUAL_REFERENCE" else ("geometry:ref",),
            boundary_sides,
        )
    else:
        bathroom_edge = ConnectionEdge(
            "bathroom-connection", ("bedroom-1", "primary-bathroom"),
            opening_id, "PROPOSED" if origin == "MANUAL_REFERENCE" else "SUPPORTED",
            ("hand-authored-graph",) if origin == "MANUAL_REFERENCE" else ("geometry:target",),
            boundary_sides,
        )
    connections = (
        ConnectionEdge("bedroom-dressing:" + role.lower(), ("bedroom-1", "dressing-room"),
                       "open-passage:" + role.lower(), "SUPPORTED", ("passage-evidence",)),
        bathroom_edge,
    )
    complete = coverage == "COMPLETE"
    cover = RelationCoverage(
        "primary-bathroom", coverage,
        ("hand-authored-coverage",) if origin == "MANUAL_REFERENCE" and complete
        else (("coverage:" + role.lower(),) if complete else ()),
    )
    return SpatialGraph(
        source_id=role.lower() + "-84a",
        role=role,
        frame_id=role + ":page4",
        coordinate_id=role + ":native",
        coordinate_convention="IMAGE_NATIVE_X_RIGHT_Y_DOWN",
        origin=origin,
        spaces=spaces,
        openings=openings,
        connections=connections,
        connection_coverage=(cover,),
    )


def bathroom_correspondence(origin):
    status = "PROPOSED" if origin == "MANUAL_REFERENCE" else "SUPPORTED"
    evidence = ("hand-authored-space-match",) if origin == "MANUAL_REFERENCE" else ("space-match",)
    return SpaceCorrespondence("primary-bathroom", "primary-bathroom", status, evidence)


def region_mask(region_id, mask, *, frame_id="page4", coordinate_id="native",
                status="SUPPORTED"):
    return RegionMask(
        region_id, frame_id, coordinate_id, mask.astype(bool),
        "PARTITIONED", "OBSERVED_RECTANGLE", status, ("geometry:" + region_id,),
    )


class SpatialGraphTests(unittest.TestCase):
    def test_84a_authored_graph_exposes_the_expected_topology_candidate(self):
        reference = bathroom_graph("REFERENCE", "MANUAL_REFERENCE")
        target = bathroom_graph("TARGET", "MANUAL_REFERENCE")

        result = compare_focus_connection(reference, target, "부부욕실",
                                          bathroom_correspondence("MANUAL_REFERENCE"))

        self.assertEqual(result.status, "CANDIDATE")
        self.assertEqual((result.before_space, result.after_space), ("드레스룸", "침실1"))
        self.assertEqual((result.before_side, result.after_side), (None, None))
        self.assertIsNone(result.sentence_ko)
        self.assertEqual(result.reason, "MANUAL_GRAPH_REQUIRES_DRAWING_GROUNDING")

    def test_supported_graph_delta_can_generate_drawing_direction_sentence(self):
        reference = bathroom_graph("REFERENCE", "DRAWING_OBSERVATION")
        target = bathroom_graph("TARGET", "DRAWING_OBSERVATION")

        result = compare_focus_connection(reference, target, "부부욕실",
                                          bathroom_correspondence("DRAWING_OBSERVATION"))

        self.assertEqual(result.status, "SUPPORTED")
        self.assertEqual(result.sentence_ko,
                         "부부욕실 입구가 드레스룸 동쪽에서 침실1 북쪽으로 변경되었습니다.")

    def test_incomplete_coverage_does_not_turn_missing_edge_into_change(self):
        reference = bathroom_graph("REFERENCE", "DRAWING_OBSERVATION")
        target = bathroom_graph("TARGET", "DRAWING_OBSERVATION", coverage="PARTIAL")

        result = compare_focus_connection(reference, target, "부부욕실",
                                          bathroom_correspondence("DRAWING_OBSERVATION"))

        self.assertEqual(result.status, "UNDETERMINED")
        self.assertIsNone(result.sentence_ko)
        self.assertEqual(result.reason, "DIRECT_CONNECTION_COVERAGE_INCOMPLETE")

    def test_cross_drawing_room_identity_is_required(self):
        reference = bathroom_graph("REFERENCE", "DRAWING_OBSERVATION")
        target = bathroom_graph("TARGET", "DRAWING_OBSERVATION")

        result = compare_focus_connection(reference, target, "부부욕실")

        self.assertEqual(result.status, "UNDETERMINED")
        self.assertIsNone(result.sentence_ko)
        self.assertEqual(result.reason, "FOCUS_SPACE_CORRESPONDENCE_NOT_GROUNDED")

    def test_adjacency_is_not_treated_as_a_door_connection(self):
        reference = bathroom_graph("REFERENCE", "DRAWING_OBSERVATION")
        target = bathroom_graph("TARGET", "DRAWING_OBSERVATION")
        target = replace(
            target,
            connections=tuple(edge for edge in target.connections
                              if "primary-bathroom" not in edge.space_ids),
            adjacencies=(AdjacencyEdge("bathroom-adjacency",
                                       ("primary-bathroom", "bedroom-1"),
                                       "SUPPORTED", ("adjacency-evidence",)),),
        )

        result = compare_focus_connection(reference, target, "부부욕실",
                                          bathroom_correspondence("DRAWING_OBSERVATION"))

        self.assertEqual(result.status, "UNDETERMINED")
        self.assertIsNone(result.sentence_ko)
        self.assertEqual(result.reason, "FOCUS_SPACE_REQUIRES_UNIQUE_DIRECT_ACCESS_MATCH")

    def test_unrecognized_space_labels_block_customer_sentence(self):
        reference = bathroom_graph("REFERENCE", "DRAWING_OBSERVATION")
        target = bathroom_graph("TARGET", "DRAWING_OBSERVATION")
        target = SpatialGraph(
            source_id=target.source_id,
            role=target.role,
            frame_id=target.frame_id,
            coordinate_id=target.coordinate_id,
            coordinate_convention=target.coordinate_convention,
            origin=target.origin,
            spaces=tuple(SpaceNode(space.space_id, space.label) for space in target.spaces),
            openings=target.openings,
            connections=target.connections,
            connection_coverage=target.connection_coverage,
        )

        result = compare_focus_connection(reference, target, "부부욕실",
                                          bathroom_correspondence("DRAWING_OBSERVATION"))

        self.assertEqual(result.status, "UNDETERMINED")
        self.assertIsNone(result.sentence_ko)
        self.assertEqual(result.reason, "SPACE_LABEL_GROUNDING_MISSING")

    def test_boundary_side_uses_native_image_axes_and_requires_supported_evidence(self):
        polygon = ((0, 0), (100, 0), (100, 80), (0, 80))
        east = derive_boundary_side(
            polygon, (100, 40), coordinate_id="ref:native", opening_coordinate_id="ref:native",
            space_geometry_status="SUPPORTED", opening_geometry_status="SUPPORTED",
            space_evidence_ids=("space-boundary",),
            opening_evidence_ids=("door-jamb",), max_distance_native_px=2,
        )
        north = derive_boundary_side(
            polygon, (50, 0), coordinate_id="ref:native", opening_coordinate_id="ref:native",
            space_geometry_status="SUPPORTED", opening_geometry_status="SUPPORTED",
            space_evidence_ids=("space-boundary",),
            opening_evidence_ids=("door-jamb",), max_distance_native_px=2,
        )
        east_reversed_winding = derive_boundary_side(
            tuple(reversed(polygon)), (100, 40), coordinate_id="ref:native",
            opening_coordinate_id="ref:native", space_geometry_status="SUPPORTED",
            opening_geometry_status="SUPPORTED", space_evidence_ids=("space-boundary",),
            opening_evidence_ids=("door-jamb",), max_distance_native_px=2,
        )
        ungrounded = derive_boundary_side(
            polygon, (100, 40), coordinate_id="ref:native", opening_coordinate_id="ref:native",
            space_geometry_status="SUPPORTED", opening_geometry_status="PROPOSED",
            space_evidence_ids=("space-boundary",),
            opening_evidence_ids=("door-jamb",), max_distance_native_px=2,
        )

        self.assertEqual((east.side, east.status), ("EAST", "SUPPORTED"))
        self.assertEqual((north.side, north.status), ("NORTH", "SUPPORTED"))
        self.assertEqual(east_reversed_winding.side, "EAST")
        self.assertIsNone(ungrounded.side)
        self.assertEqual(ungrounded.status, "UNDETERMINED")

    def test_boundary_side_rejects_mismatched_frames_and_diagonal_edges(self):
        with self.assertRaises(ValueError):
            derive_boundary_side(
                ((0, 0), (100, 0), (100, 80)), (100, 40),
                coordinate_id="ref:native", opening_coordinate_id="target:native",
                space_geometry_status="SUPPORTED", opening_geometry_status="SUPPORTED",
                space_evidence_ids=("space",),
                opening_evidence_ids=("opening",), max_distance_native_px=2,
            )
        diagonal = derive_boundary_side(
            ((0, 0), (100, 100), (0, 100)), (50, 50),
            coordinate_id="ref:native", opening_coordinate_id="ref:native",
            space_geometry_status="SUPPORTED", opening_geometry_status="SUPPORTED",
            space_evidence_ids=("space",),
            opening_evidence_ids=("opening",), max_distance_native_px=2,
        )
        self.assertIsNone(diagonal.side)
        self.assertEqual(diagonal.reason, "BOUNDARY_NOT_ALIGNED_TO_DRAWING_AXES")

    def test_bedroom_region_is_parent_rectangle_minus_child_spaces(self):
        base_mask = np.zeros((12, 12), dtype=bool)
        base_mask[1:11, 1:11] = True
        base = region_mask("suite-envelope", base_mask)
        exclusions = []
        for region_id, (y1, y2, x1, x2) in (
            ("dressing-room", (1, 4, 1, 4)),
            ("primary-bathroom", (1, 4, 5, 8)),
            ("balcony-1", (8, 11, 1, 4)),
            ("outdoor-unit-room", (8, 11, 5, 8)),
        ):
            mask = np.zeros_like(base_mask)
            mask[y1:y2, x1:x2] = True
            exclusions.append(region_mask(region_id, mask))

        bedroom = subtract_region_masks(
            "bedroom-1-region", base, exclusions, operation="DIFFERENCE",
            coverage_status="COMPLETE", coverage_evidence_ids=("coverage:bedroom-1",),
        )

        self.assertEqual((bedroom.kind, bedroom.status), ("PARTITIONED", "SUPPORTED"))
        self.assertFalse(bedroom.mask[2:4, 2:4].any())
        self.assertFalse(bedroom.mask[2:4, 6:8].any())
        self.assertFalse(bedroom.mask[8:11, 1:4].any())
        self.assertFalse(bedroom.mask[8:11, 5:8].any())
        self.assertTrue(bedroom.mask[5:7, 5:7].all())
        self.assertEqual(len(bedroom.excluded_region_ids), 4)
        self.assertFalse(bedroom.mask.flags.writeable)

    def test_open_plan_residual_stays_unassigned_until_label_grounding(self):
        apartment_mask = np.ones((10, 10), dtype=bool)
        apartment = region_mask("apartment-interior", apartment_mask)
        bedroom_mask = np.zeros_like(apartment_mask)
        bedroom_mask[1:4, 1:4] = True
        entry_polygon_mask = np.zeros_like(apartment_mask)
        entry_polygon_mask[6:9, 1:3] = True
        entry_polygon_mask[7:9, 3:5] = True
        bedroom = region_mask("bedroom-2", bedroom_mask)
        entry = region_mask("entry", entry_polygon_mask)

        residual = subtract_region_masks(
            "open-plan-residual", apartment, (bedroom, entry), operation="RESIDUAL",
            coverage_status="COMPLETE", coverage_evidence_ids=("coverage:apartment",),
        )

        self.assertEqual((residual.kind, residual.status), ("UNASSIGNED", "SUPPORTED"))
        self.assertFalse(residual.mask[1:4, 1:4].any())
        self.assertFalse((residual.mask & entry_polygon_mask).any())
        self.assertTrue(residual.mask[5, 5])
        self.assertEqual(residual.operation, "RESIDUAL")

    def test_incomplete_space_inventory_keeps_residual_partial(self):
        base = region_mask("apartment", np.ones((4, 4), dtype=bool))
        exclusion_mask = np.zeros((4, 4), dtype=bool)
        exclusion_mask[:2, :2] = True
        exclusion = region_mask("bedroom", exclusion_mask)

        residual = subtract_region_masks(
            "residual", base, (exclusion,), operation="RESIDUAL",
            coverage_status="PARTIAL",
        )

        self.assertEqual(residual.status, "PARTIAL")
        self.assertEqual(residual.kind, "UNASSIGNED")

    def test_graph_grounding_connects_regions_to_semantic_spaces(self):
        graph = bathroom_graph("REFERENCE", "DRAWING_OBSERVATION")
        frame_id = graph.frame_id
        coordinate_id = graph.coordinate_id
        base_mask = np.ones((8, 8), dtype=bool)
        bedroom_mask = np.zeros_like(base_mask)
        bedroom_mask[1:4, 1:4] = True
        kitchen_mask = np.zeros_like(base_mask)
        kitchen_mask[4:6, 1:3] = True
        base = region_mask("apartment-interior", base_mask, frame_id=frame_id,
                           coordinate_id=coordinate_id)
        bedroom = region_mask("bedroom-1-region", bedroom_mask, frame_id=frame_id,
                              coordinate_id=coordinate_id)
        kitchen = region_mask("kitchen-region", kitchen_mask, frame_id=frame_id,
                              coordinate_id=coordinate_id)
        residual = subtract_region_masks(
            "open-plan-region", base, (bedroom, kitchen), operation="RESIDUAL",
            coverage_status="COMPLETE", coverage_evidence_ids=("coverage:apartment",),
        )
        memberships = (
            RegionMembership("living-room", "open-plan-region", "SUPPORTED",
                             ("ocr:living-room",)),
            RegionMembership("kitchen-dining", "open-plan-region", "SUPPORTED",
                             ("ocr:kitchen-dining",)),
        )
        shared = ground_residual_as_shared(residual, memberships)
        graph = replace(
            graph,
            spaces=graph.spaces + (
                SpaceNode("living-room", "거실"),
                SpaceNode("kitchen-dining", "주방/식당"),
            ),
            regions=(base, bedroom, kitchen, shared),
            region_memberships=(
                RegionMembership("bedroom-1", "bedroom-1-region", "SUPPORTED",
                                 ("ocr:bedroom-1", "geometry:bedroom-1")),
            ) + memberships,
        )

        self.assertEqual(len(graph.region_memberships), 3)
        self.assertEqual(shared.kind, "SHARED")
        self.assertEqual(shared.operation, "RESIDUAL")

    def test_partial_residual_cannot_be_grounded_as_shared(self):
        base = region_mask("base", np.ones((4, 4), dtype=bool))
        exclusion_mask = np.zeros((4, 4), dtype=bool)
        exclusion_mask[:2, :2] = True
        excluded = region_mask("bedroom", exclusion_mask)
        residual = subtract_region_masks(
            "residual", base, (excluded,), operation="RESIDUAL",
            coverage_status="PARTIAL",
        )
        memberships = (
            RegionMembership("living-room", "residual", "SUPPORTED", ("ocr:living",)),
            RegionMembership("kitchen-dining", "residual", "SUPPORTED", ("ocr:kitchen",)),
        )

        with self.assertRaisesRegex(ValueError, "Incomplete residual"):
            ground_residual_as_shared(residual, memberships)
        complete_residual = replace(residual, status="SUPPORTED",
                                    evidence_ids=("coverage:complete",))
        with self.assertRaisesRegex(ValueError, "multiple grounded"):
            ground_residual_as_shared(complete_residual, memberships[:1])

    def test_shared_region_requires_multiple_grounded_space_memberships(self):
        graph = bathroom_graph("REFERENCE", "DRAWING_OBSERVATION")
        base = region_mask("base", np.ones((4, 4), dtype=bool),
                           frame_id=graph.frame_id, coordinate_id=graph.coordinate_id)
        excluded_mask = np.zeros((4, 4), dtype=bool)
        excluded_mask[:2, :2] = True
        excluded = region_mask("bedroom-region", excluded_mask,
                               frame_id=graph.frame_id, coordinate_id=graph.coordinate_id)
        residual = subtract_region_masks(
            "shared-residual", base, (excluded,), operation="RESIDUAL",
            coverage_status="COMPLETE", coverage_evidence_ids=("coverage",),
        )
        shared = replace(residual, kind="SHARED")

        with self.assertRaisesRegex(ValueError, "at least two grounded"):
            replace(graph, regions=(base, excluded, shared))

    def test_region_subtraction_rejects_mismatched_source_frames(self):
        base = region_mask("base", np.ones((4, 4), dtype=bool))
        other_mask = np.zeros((4, 4), dtype=bool)
        other_mask[:2, :2] = True
        other = region_mask("other", other_mask, frame_id="target-page")

        with self.assertRaises(ValueError):
            subtract_region_masks(
                "residual", base, (other,), operation="RESIDUAL",
                coverage_status="COMPLETE", coverage_evidence_ids=("coverage",),
            )

    def test_region_subtraction_rejects_exclusions_outside_parent(self):
        base_mask = np.zeros((4, 4), dtype=bool)
        base_mask[:2, :2] = True
        excluded_mask = np.zeros((4, 4), dtype=bool)
        excluded_mask[2:, 2:] = True
        base = region_mask("base", base_mask)
        excluded = region_mask("excluded", excluded_mask)

        with self.assertRaisesRegex(ValueError, "does not overlap"):
            subtract_region_masks(
                "residual", base, (excluded,), operation="RESIDUAL",
                coverage_status="COMPLETE", coverage_evidence_ids=("coverage",),
            )


if __name__ == "__main__":
    unittest.main()
