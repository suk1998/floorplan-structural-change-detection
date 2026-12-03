"""Evidence-bound spatial graph primitives and local connection comparison."""

from dataclasses import dataclass, field, replace
import math
from typing import Literal, Sequence

import numpy as np

from ontology.vocabulary import normalize_label


Side = Literal["NORTH", "EAST", "SOUTH", "WEST"]
GroundingStatus = Literal["PROPOSED", "SUPPORTED", "VERIFIED"]
CoverageStatus = Literal["COMPLETE", "PARTIAL", "UNKNOWN"]
GraphOrigin = Literal["MANUAL_REFERENCE", "DRAWING_OBSERVATION"]
AccessMode = Literal["DOOR", "OPEN_PASSAGE", "OPEN_PLAN", "UNKNOWN"]
RegionKind = Literal["PARTITIONED", "SHARED", "UNASSIGNED", "UNKNOWN"]
RegionOperation = Literal["OBSERVED_RECTANGLE", "OBSERVED_POLYGON", "DIFFERENCE", "RESIDUAL"]
RegionStatus = Literal["PROPOSED", "PARTIAL", "SUPPORTED", "VERIFIED"]


@dataclass(frozen=True)
class SpaceNode:
    space_id: str
    label: str
    label_evidence_ids: tuple[str, ...] = ()
    label_bbox_native: tuple[float, float, float, float] | None = None
    polygon_native: tuple[tuple[float, float], ...] | None = None
    geometry_status: GroundingStatus = "PROPOSED"
    geometry_evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpeningNode:
    """Source-local access feature; a code is a designation, not an identity."""

    opening_id: str
    mode: AccessMode
    code: str | None = None
    point_native: tuple[float, float] | None = None
    geometry_status: GroundingStatus = "PROPOSED"
    geometry_evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AdjacencyEdge:
    relation_id: str
    space_ids: tuple[str, str]
    status: GroundingStatus
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class BoundarySideClaim:
    space_id: str
    side: Side
    status: GroundingStatus
    coordinate_id: str
    evidence_ids: tuple[str, ...]

    def __post_init__(self):
        if self.side not in ("NORTH", "EAST", "SOUTH", "WEST"):
            raise ValueError("Unknown drawing-axis side.")
        if self.status not in ("PROPOSED", "SUPPORTED", "VERIFIED"):
            raise ValueError("Unknown boundary-side grounding status.")


@dataclass(frozen=True)
class ConnectionEdge:
    connection_id: str
    space_ids: tuple[str, str]
    opening_id: str
    status: GroundingStatus
    evidence_ids: tuple[str, ...]
    boundary_sides: tuple[BoundarySideClaim, ...] = ()


@dataclass(frozen=True)
class RelationCoverage:
    space_id: str
    status: CoverageStatus
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpaceCorrespondence:
    reference_space_id: str
    target_space_id: str
    status: GroundingStatus
    evidence_ids: tuple[str, ...]

    def __post_init__(self):
        if not self.reference_space_id or not self.target_space_id:
            raise ValueError("Space correspondence requires both source-local identifiers.")
        if self.status not in ("PROPOSED", "SUPPORTED", "VERIFIED"):
            raise ValueError("Unknown space-correspondence status.")
        if self.status in ("SUPPORTED", "VERIFIED") and not self.evidence_ids:
            raise ValueError("Grounded space correspondence requires evidence identifiers.")


@dataclass(frozen=True)
class RegionMask:
    """Source-frame region geometry with explicit derivation and coverage."""

    region_id: str
    frame_id: str
    coordinate_id: str
    mask: np.ndarray = field(repr=False, compare=False)
    kind: RegionKind
    operation: RegionOperation
    status: RegionStatus
    evidence_ids: tuple[str, ...] = ()
    parent_region_ids: tuple[str, ...] = ()
    excluded_region_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if not all((self.region_id, self.frame_id, self.coordinate_id)):
            raise ValueError("A region requires source-frame identifiers.")
        if self.kind not in ("PARTITIONED", "SHARED", "UNASSIGNED", "UNKNOWN"):
            raise ValueError("Unknown spatial region kind.")
        if self.operation not in ("OBSERVED_RECTANGLE", "OBSERVED_POLYGON", "DIFFERENCE", "RESIDUAL"):
            raise ValueError("Unknown region derivation.")
        if self.status not in ("PROPOSED", "PARTIAL", "SUPPORTED", "VERIFIED"):
            raise ValueError("Unknown region status.")
        if (not isinstance(self.mask, np.ndarray) or self.mask.dtype != np.bool_
                or self.mask.ndim != 2 or not self.mask.any()):
            raise ValueError("Region mask must be a nonempty 2D boolean array.")
        if self.status in ("SUPPORTED", "VERIFIED") and not self.evidence_ids:
            raise ValueError("Grounded regions require evidence identifiers.")
        if self.operation in ("DIFFERENCE", "RESIDUAL"):
            if not self.parent_region_ids or not self.excluded_region_ids:
                raise ValueError("Derived regions require parent and excluded region identifiers.")
            if self.operation == "DIFFERENCE" and self.kind not in ("PARTITIONED", "UNKNOWN"):
                raise ValueError("A local difference cannot assert a shared residual region.")
        elif self.parent_region_ids or self.excluded_region_ids:
            raise ValueError("Observed regions cannot declare subtraction lineage.")
        readonly = np.frombuffer(self.mask.tobytes(), dtype=np.bool_).reshape(self.mask.shape)
        object.__setattr__(self, "mask", readonly)


@dataclass(frozen=True)
class RegionMembership:
    space_id: str
    region_id: str
    status: GroundingStatus
    evidence_ids: tuple[str, ...]

    def __post_init__(self):
        if not self.space_id or not self.region_id:
            raise ValueError("Region membership requires space and region identifiers.")
        if self.status not in ("PROPOSED", "SUPPORTED", "VERIFIED"):
            raise ValueError("Unknown region membership status.")
        if self.status in ("SUPPORTED", "VERIFIED") and not self.evidence_ids:
            raise ValueError("Grounded region membership requires evidence identifiers.")


@dataclass(frozen=True)
class SpatialGraph:
    source_id: str
    role: Literal["REFERENCE", "TARGET"]
    frame_id: str
    coordinate_id: str
    coordinate_convention: Literal["IMAGE_NATIVE_X_RIGHT_Y_DOWN"]
    origin: GraphOrigin
    spaces: tuple[SpaceNode, ...]
    openings: tuple[OpeningNode, ...]
    connections: tuple[ConnectionEdge, ...]
    connection_coverage: tuple[RelationCoverage, ...]
    adjacencies: tuple[AdjacencyEdge, ...] = ()
    regions: tuple[RegionMask, ...] = ()
    region_memberships: tuple[RegionMembership, ...] = ()

    def __post_init__(self):
        if not all((self.source_id, self.frame_id, self.coordinate_id)):
            raise ValueError("A graph requires source, frame, and coordinate identifiers.")
        if self.role not in ("REFERENCE", "TARGET"):
            raise ValueError("Unknown drawing role.")
        if self.origin not in ("MANUAL_REFERENCE", "DRAWING_OBSERVATION"):
            raise ValueError("Unknown graph origin.")
        if self.coordinate_convention != "IMAGE_NATIVE_X_RIGHT_Y_DOWN":
            raise ValueError("Spatial direction requires the declared native image-axis convention.")

        spaces = {space.space_id: space for space in self.spaces}
        openings = {opening.opening_id: opening for opening in self.openings}
        regions = {region.region_id: region for region in self.regions}
        if len(spaces) != len(self.spaces) or len(openings) != len(self.openings):
            raise ValueError("Space and opening identifiers must be unique.")
        if len(regions) != len(self.regions):
            raise ValueError("Region identifiers must be unique.")
        mask_shape = None
        for region in self.regions:
            if region.frame_id != self.frame_id or region.coordinate_id != self.coordinate_id:
                raise ValueError("Regions must use the graph's source frame.")
            if mask_shape is None:
                mask_shape = region.mask.shape
            elif region.mask.shape != mask_shape:
                raise ValueError("Regions in one graph must have identical native dimensions.")
            if any(parent not in regions for parent in region.parent_region_ids + region.excluded_region_ids):
                raise ValueError("Derived region lineage must resolve within the graph.")
        if any(opening.mode not in ("DOOR", "OPEN_PASSAGE", "OPEN_PLAN", "UNKNOWN")
               for opening in self.openings):
            raise ValueError("Unknown access mode.")
        if any(not space.label.strip() for space in self.spaces):
            raise ValueError("Space labels must be nonempty.")
        for space in self.spaces:
            if space.geometry_status not in ("PROPOSED", "SUPPORTED", "VERIFIED"):
                raise ValueError("Unknown space geometry status.")
            if space.polygon_native is not None:
                _validated_polygon(space.polygon_native)
            if space.geometry_status in ("SUPPORTED", "VERIFIED") and (
                    space.polygon_native is None or not space.geometry_evidence_ids):
                raise ValueError("Grounded space geometry requires a polygon and evidence identifiers.")
            if space.label_bbox_native is not None:
                x1, y1, x2, y2 = space.label_bbox_native
                if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                    raise ValueError("Space label bbox must be a finite, nonempty native rectangle.")
        for opening in self.openings:
            if opening.geometry_status not in ("PROPOSED", "SUPPORTED", "VERIFIED"):
                raise ValueError("Unknown opening geometry status.")
            if opening.geometry_status in ("SUPPORTED", "VERIFIED") and (
                    opening.point_native is None or not opening.geometry_evidence_ids):
                raise ValueError("Grounded opening geometry requires a point and evidence identifiers.")
            if opening.point_native is not None and (
                    len(opening.point_native) != 2 or not all(math.isfinite(value) for value in opening.point_native)):
                raise ValueError("Opening point must be a finite native coordinate.")
        labels = [normalize_label(space.label) for space in self.spaces]
        if any(not label for label in labels) or len(set(labels)) != len(labels):
            raise ValueError("Space labels must be nonempty and unique within a drawing.")

        connection_ids = set()
        for connection in self.connections:
            if connection.connection_id in connection_ids:
                raise ValueError("Connection identifiers must be unique.")
            connection_ids.add(connection.connection_id)
            if (len(connection.space_ids) != 2 or connection.space_ids[0] == connection.space_ids[1]
                    or any(space_id not in spaces for space_id in connection.space_ids)):
                raise ValueError("A connection must link two distinct known spaces.")
            if connection.opening_id not in openings:
                raise ValueError("A connection must reference a known opening or passage.")
            if connection.status not in ("PROPOSED", "SUPPORTED", "VERIFIED"):
                raise ValueError("Unknown connection grounding status.")
            if connection.status in ("SUPPORTED", "VERIFIED") and not connection.evidence_ids:
                raise ValueError("Grounded connections require evidence identifiers.")
            if (connection.status in ("SUPPORTED", "VERIFIED")
                    and openings[connection.opening_id].mode == "UNKNOWN"):
                raise ValueError("A grounded connection requires a resolved access mode.")
            if any(claim.space_id not in connection.space_ids for claim in connection.boundary_sides):
                raise ValueError("Boundary-side assertions must refer to a connected space.")
            if len({claim.space_id for claim in connection.boundary_sides}) != len(connection.boundary_sides):
                raise ValueError("Each connected space can have at most one boundary-side assertion.")
            if any(claim.coordinate_id != self.coordinate_id for claim in connection.boundary_sides):
                raise ValueError("Boundary-side assertions must use the graph coordinate frame.")
            if any(claim.status in ("SUPPORTED", "VERIFIED") and not claim.evidence_ids
                   for claim in connection.boundary_sides):
                raise ValueError("Grounded boundary-side assertions require evidence identifiers.")

        coverage_by_space = {}
        for coverage in self.connection_coverage:
            if coverage.space_id not in spaces or coverage.space_id in coverage_by_space:
                raise ValueError("Coverage must uniquely reference a known space.")
            if coverage.status not in ("COMPLETE", "PARTIAL", "UNKNOWN"):
                raise ValueError("Unknown connection coverage status.")
            if coverage.status == "COMPLETE" and not coverage.evidence_ids:
                raise ValueError("Complete connection coverage requires evidence identifiers.")
            coverage_by_space[coverage.space_id] = coverage
        adjacency_ids = set()
        for relation in self.adjacencies:
            if relation.relation_id in adjacency_ids:
                raise ValueError("Adjacency identifiers must be unique.")
            adjacency_ids.add(relation.relation_id)
            if (len(relation.space_ids) != 2 or relation.space_ids[0] == relation.space_ids[1]
                    or any(space_id not in spaces for space_id in relation.space_ids)):
                raise ValueError("Adjacency must link two distinct known spaces.")
            if relation.status not in ("PROPOSED", "SUPPORTED", "VERIFIED"):
                raise ValueError("Unknown adjacency grounding status.")
            if relation.status in ("SUPPORTED", "VERIFIED") and not relation.evidence_ids:
                raise ValueError("Grounded adjacency requires evidence identifiers.")
        membership_keys = set()
        memberships_by_region = {}
        for membership in self.region_memberships:
            key = (membership.space_id, membership.region_id)
            if key in membership_keys:
                raise ValueError("Region membership pairs must be unique.")
            membership_keys.add(key)
            if membership.space_id not in spaces or membership.region_id not in regions:
                raise ValueError("Region membership must reference known graph nodes.")
            memberships_by_region.setdefault(membership.region_id, []).append(membership)
        for region_id, region in regions.items():
            memberships = memberships_by_region.get(region_id, [])
            grounded = [item for item in memberships if item.status in ("SUPPORTED", "VERIFIED")]
            if region.kind == "UNASSIGNED" and grounded:
                raise ValueError("An unassigned residual cannot have grounded space memberships.")
            if region.kind == "SHARED" and len(grounded) < 2:
                raise ValueError("A shared region requires at least two grounded space memberships.")
            if region.kind == "PARTITIONED" and len(grounded) > 1:
                raise ValueError("A partitioned region cannot belong to multiple grounded spaces.")


@dataclass(frozen=True)
class BoundarySideObservation:
    side: Side | None
    status: Literal["SUPPORTED", "UNDETERMINED"]
    segment_index: int | None
    distance_native_px: float | None
    evidence_ids: tuple[str, ...]
    reason: str | None = None


@dataclass(frozen=True)
class AccessContextChange:
    status: Literal["SUPPORTED", "CANDIDATE", "UNDETERMINED"]
    focus_space: str
    before_space: str | None
    after_space: str | None
    before_side: Side | None
    after_side: Side | None
    sentence_ko: str | None
    reason: str


def _point_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    t = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared))
    projection = (start[0] + t * dx, start[1] + t * dy)
    return math.hypot(point[0] - projection[0], point[1] - projection[1])


def _validated_polygon(
    polygon: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[float, float], ...], float]:
    if any(len(point) != 2 for point in polygon):
        raise ValueError("Polygon vertices must be 2D coordinates.")
    points = tuple((float(point[0]), float(point[1])) for point in polygon)
    if len(points) > 3 and points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3 or not all(math.isfinite(v) for p in points for v in p):
        raise ValueError("A finite polygon with at least three points is required.")
    if any(points[i] == points[(i + 1) % len(points)] for i in range(len(points))):
        raise ValueError("Space polygon contains a zero-length edge.")
    area_twice = sum(
        points[i][0] * points[(i + 1) % len(points)][1]
        - points[(i + 1) % len(points)][0] * points[i][1]
        for i in range(len(points))
    )
    if abs(area_twice) <= 1e-9:
        raise ValueError("Space polygon has no measurable area.")
    scale = max(1.0, *(abs(value) for point in points for value in point))
    epsilon = scale * scale * 1e-12

    def orientation(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, point):
        return (min(a[0], b[0]) - epsilon <= point[0] <= max(a[0], b[0]) + epsilon
                and min(a[1], b[1]) - epsilon <= point[1] <= max(a[1], b[1]) + epsilon)

    def intersects(a, b, c, d):
        ab_c, ab_d = orientation(a, b, c), orientation(a, b, d)
        cd_a, cd_b = orientation(c, d, a), orientation(c, d, b)
        if ((ab_c > epsilon and ab_d < -epsilon or ab_c < -epsilon and ab_d > epsilon)
                and (cd_a > epsilon and cd_b < -epsilon or cd_a < -epsilon and cd_b > epsilon)):
            return True
        return ((abs(ab_c) <= epsilon and on_segment(a, b, c))
                or (abs(ab_d) <= epsilon and on_segment(a, b, d))
                or (abs(cd_a) <= epsilon and on_segment(c, d, a))
                or (abs(cd_b) <= epsilon and on_segment(c, d, b)))

    count = len(points)
    for first in range(count):
        a, b = points[first], points[(first + 1) % count]
        for second in range(first + 1, count):
            if second == (first + 1) % count or (second + 1) % count == first:
                continue
            c, d = points[second], points[(second + 1) % count]
            if intersects(a, b, c, d):
                raise ValueError("Space polygon is not a simple boundary.")
    return points, area_twice


def subtract_region_masks(
    region_id: str,
    base: RegionMask,
    excluded: Sequence[RegionMask],
    *,
    operation: Literal["DIFFERENCE", "RESIDUAL"],
    coverage_status: CoverageStatus,
    coverage_evidence_ids: tuple[str, ...] = (),
) -> RegionMask:
    """Subtract known spaces from a parent region without naming a residual."""
    excluded = tuple(excluded)
    if not region_id or not excluded:
        raise ValueError("A derived region requires an identifier and exclusions.")
    if operation not in ("DIFFERENCE", "RESIDUAL"):
        raise ValueError("Only difference and residual derivations are supported.")
    if coverage_status not in ("COMPLETE", "PARTIAL", "UNKNOWN"):
        raise ValueError("Unknown exclusion coverage status.")
    if coverage_status == "COMPLETE" and not coverage_evidence_ids:
        raise ValueError("Complete exclusion coverage requires evidence identifiers.")
    if len({item.region_id for item in excluded}) != len(excluded):
        raise ValueError("Excluded region identifiers must be unique.")
    if base.region_id in {item.region_id for item in excluded}:
        raise ValueError("A parent region cannot subtract itself.")
    for item in (base, *excluded):
        if (item.frame_id != base.frame_id or item.coordinate_id != base.coordinate_id
                or item.mask.shape != base.mask.shape):
            raise ValueError("All region masks must share frame, coordinates, and dimensions.")

    removed = np.zeros(base.mask.shape, dtype=np.bool_)
    for item in excluded:
        if not np.any(base.mask & item.mask):
            raise ValueError(f"Excluded region does not overlap its parent: {item.region_id}")
        removed |= item.mask
    result = base.mask & ~removed
    if not result.any():
        raise ValueError("Subtraction removed the entire parent region.")

    all_grounded = all(item.status in ("SUPPORTED", "VERIFIED") for item in (base, *excluded))
    status: RegionStatus = ("SUPPORTED" if coverage_status == "COMPLETE" and all_grounded
                            else "PARTIAL")
    evidence_ids = tuple(dict.fromkeys(
        base.evidence_ids + tuple(eid for item in excluded for eid in item.evidence_ids)
        + coverage_evidence_ids
    ))
    return RegionMask(
        region_id=region_id,
        frame_id=base.frame_id,
        coordinate_id=base.coordinate_id,
        mask=result,
        kind="PARTITIONED" if operation == "DIFFERENCE" else "UNASSIGNED",
        operation=operation,
        status=status,
        evidence_ids=evidence_ids,
        parent_region_ids=(base.region_id,),
        excluded_region_ids=tuple(item.region_id for item in excluded),
    )


def ground_residual_as_shared(
    residual: RegionMask,
    memberships: Sequence[RegionMembership],
) -> RegionMask:
    """Name an open-plan residual shared only after multiple spaces are grounded to it."""
    memberships = tuple(memberships)
    if residual.operation != "RESIDUAL" or residual.kind != "UNASSIGNED":
        raise ValueError("Only an unassigned residual region can be grounded as shared.")
    if residual.status not in ("SUPPORTED", "VERIFIED"):
        raise ValueError("Incomplete residual geometry cannot be grounded as a shared region.")
    if not memberships or any(item.region_id != residual.region_id for item in memberships):
        raise ValueError("Every membership must reference the residual region.")
    grounded = [item for item in memberships if item.status in ("SUPPORTED", "VERIFIED")]
    if (len({item.space_id for item in grounded}) < 2
            or any(item.status not in ("SUPPORTED", "VERIFIED") for item in memberships)):
        raise ValueError("A shared residual requires multiple grounded space memberships.")
    evidence_ids = tuple(dict.fromkeys(
        residual.evidence_ids + tuple(eid for item in memberships for eid in item.evidence_ids)
    ))
    return replace(residual, kind="SHARED", evidence_ids=evidence_ids)


def derive_boundary_side(
    polygon: Sequence[Sequence[float]],
    opening_point: Sequence[float],
    *,
    coordinate_id: str,
    opening_coordinate_id: str,
    space_geometry_status: GroundingStatus,
    opening_geometry_status: GroundingStatus,
    space_evidence_ids: tuple[str, ...],
    opening_evidence_ids: tuple[str, ...],
    max_distance_native_px: float,
    max_axis_deviation_degrees: float = 15.0,
) -> BoundarySideObservation:
    """Derive a page-axis side from a supported polygon and opening point.

    Coordinates use native image axes: +x is right and +y is down. The polygon
    must be an ordered, simple boundary in the same source frame as the opening.
    """
    if coordinate_id != opening_coordinate_id:
        raise ValueError("Space boundary and opening must use the same coordinate frame.")
    if (not math.isfinite(max_distance_native_px) or max_distance_native_px <= 0
            or not math.isfinite(max_axis_deviation_degrees)
            or not 0 <= max_axis_deviation_degrees < 45):
        raise ValueError("Distance and axis-deviation limits are invalid.")
    if len(opening_point) != 2:
        raise ValueError("Opening point must be a 2D coordinate.")
    points, area_twice = _validated_polygon(polygon)
    point = (float(opening_point[0]), float(opening_point[1]))
    if not all(math.isfinite(v) for v in point):
        raise ValueError("Opening point must be finite.")

    distances = [
        _point_segment_distance(point, points[i], points[(i + 1) % len(points)])
        for i in range(len(points))
    ]
    nearest = min(range(len(distances)), key=distances.__getitem__)
    distance = distances[nearest]
    if distance > max_distance_native_px:
        return BoundarySideObservation(None, "UNDETERMINED", None, distance, (),
                                       "OPENING_NOT_ON_SUPPORTED_SPACE_BOUNDARY")
    if sum(abs(value - distance) <= 1e-6 for value in distances) > 1:
        return BoundarySideObservation(None, "UNDETERMINED", None, distance, (),
                                       "BOUNDARY_CORNER_OR_TIE")
    if (space_geometry_status not in ("SUPPORTED", "VERIFIED")
            or opening_geometry_status not in ("SUPPORTED", "VERIFIED")
            or not space_evidence_ids or not opening_evidence_ids):
        return BoundarySideObservation(None, "UNDETERMINED", nearest, distance, (),
                                       "BOUNDARY_OR_OPENING_LACKS_GROUNDING")

    start = points[nearest]
    end = points[(nearest + 1) % len(points)]
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return BoundarySideObservation(None, "UNDETERMINED", nearest, distance, (),
                                       "DEGENERATE_BOUNDARY_SEGMENT")

    winding = 1.0 if area_twice > 0 else -1.0
    outward_x, outward_y = winding * dy / length, -winding * dx / length
    deviation = math.degrees(math.atan2(min(abs(outward_x), abs(outward_y)),
                                        max(abs(outward_x), abs(outward_y))))
    if deviation > max_axis_deviation_degrees:
        return BoundarySideObservation(None, "UNDETERMINED", nearest, distance, (),
                                       "BOUNDARY_NOT_ALIGNED_TO_DRAWING_AXES")

    if abs(outward_x) >= abs(outward_y):
        side: Side = "EAST" if outward_x > 0 else "WEST"
    else:
        side = "SOUTH" if outward_y > 0 else "NORTH"
    return BoundarySideObservation(side, "SUPPORTED", nearest, distance,
                                   tuple(dict.fromkeys(space_evidence_ids + opening_evidence_ids)))


def compare_focus_connection(
    reference: SpatialGraph,
    target: SpatialGraph,
    focus_space_label: str,
    correspondence: SpaceCorrespondence | None = None,
) -> AccessContextChange:
    """Compare a room's direct access context without inferring door identity."""
    if reference.role != "REFERENCE" or target.role != "TARGET":
        raise ValueError("Graphs must be passed in Reference, Target order.")
    focus_key = normalize_label(focus_space_label)
    ref_spaces = {normalize_label(space.label): space for space in reference.spaces}
    target_spaces = {normalize_label(space.label): space for space in target.spaces}
    focus = ref_spaces.get(focus_key)
    target_focus = target_spaces.get(focus_key)
    if focus is None or target_focus is None:
        return AccessContextChange("UNDETERMINED", focus_space_label, None, None, None, None, None,
                                   "FOCUS_SPACE_NOT_UNIQUELY_PRESENT_IN_BOTH_DRAWINGS")
    if correspondence is None:
        return AccessContextChange("UNDETERMINED", focus.label, None, None, None, None, None,
                                   "FOCUS_SPACE_CORRESPONDENCE_NOT_GROUNDED")
    if (correspondence.reference_space_id != focus.space_id
            or correspondence.target_space_id != target_focus.space_id):
        raise ValueError("Space correspondence does not match the selected focus spaces.")
    if ((reference.origin == "DRAWING_OBSERVATION" or target.origin == "DRAWING_OBSERVATION")
            and (correspondence.status not in ("SUPPORTED", "VERIFIED")
                 or not correspondence.evidence_ids)):
        return AccessContextChange("UNDETERMINED", focus.label, None, None, None, None, None,
                                   "FOCUS_SPACE_CORRESPONDENCE_NOT_GROUNDED")

    ref_coverage = {item.space_id: item for item in reference.connection_coverage}.get(focus.space_id)
    target_coverage = {item.space_id: item for item in target.connection_coverage}.get(target_focus.space_id)
    if (ref_coverage is None or target_coverage is None
            or ref_coverage.status != "COMPLETE" or target_coverage.status != "COMPLETE"):
        return AccessContextChange("UNDETERMINED", focus.label, None, None, None, None, None,
                                   "DIRECT_CONNECTION_COVERAGE_INCOMPLETE")
    if (not ref_coverage.evidence_ids or not target_coverage.evidence_ids):
        return AccessContextChange("UNDETERMINED", focus.label, None, None, None, None, None,
                                   "COVERAGE_EVIDENCE_MISSING")

    def grounded_edges(graph, space):
        openings = {opening.opening_id: opening for opening in graph.openings}
        return [edge for edge in graph.connections
                if space.space_id in edge.space_ids and (
                    graph.origin == "MANUAL_REFERENCE"
                    or (edge.status in ("SUPPORTED", "VERIFIED") and edge.evidence_ids)
                ) and openings[edge.opening_id].mode in ("DOOR", "OPEN_PASSAGE")]

    def context(graph, space, edge):
        neighbor_id = next(item for item in edge.space_ids if item != space.space_id)
        neighbor = next(item for item in graph.spaces if item.space_id == neighbor_id)
        side_claim = next((claim for claim in edge.boundary_sides
                           if claim.space_id == neighbor_id
                           and claim.status in ("SUPPORTED", "VERIFIED")
                           and claim.evidence_ids
                           and claim.coordinate_id == graph.coordinate_id), None)
        return neighbor.label, side_claim.side if side_claim else None

    ref_edges = grounded_edges(reference, focus)
    target_edges = grounded_edges(target, target_focus)
    if len(ref_edges) != 1 or len(target_edges) != 1:
        return AccessContextChange("UNDETERMINED", focus.label, None, None, None, None, None,
                                   "FOCUS_SPACE_REQUIRES_UNIQUE_DIRECT_ACCESS_MATCH")

    before_space, before_side = context(reference, focus, ref_edges[0])
    after_space, after_side = context(target, target_focus, target_edges[0])
    ref_neighbor = next(space for space in reference.spaces
                        if normalize_label(space.label) == normalize_label(before_space))
    target_neighbor = next(space for space in target.spaces
                           if normalize_label(space.label) == normalize_label(after_space))
    if ((reference.origin == "DRAWING_OBSERVATION" or target.origin == "DRAWING_OBSERVATION") and
            (not focus.label_evidence_ids or not target_focus.label_evidence_ids
             or not ref_neighbor.label_evidence_ids or not target_neighbor.label_evidence_ids)):
        return AccessContextChange("UNDETERMINED", focus.label, before_space, after_space,
                                   before_side, after_side, None, "SPACE_LABEL_GROUNDING_MISSING")
    if normalize_label(before_space) == normalize_label(after_space) and before_side == after_side:
        return AccessContextChange("UNDETERMINED", focus.label, before_space, after_space,
                                   before_side, after_side, None, "NO_ACCESS_CONTEXT_DIFFERENCE")

    status = ("SUPPORTED" if reference.origin == "DRAWING_OBSERVATION"
              and target.origin == "DRAWING_OBSERVATION" else "CANDIDATE")
    sentence = None
    if status == "SUPPORTED":
        if before_side and after_side:
            direction_ko = {"NORTH": "북쪽", "EAST": "동쪽", "SOUTH": "남쪽", "WEST": "서쪽"}
            sentence = (f"{focus.label} 입구가 {before_space} {direction_ko[before_side]}에서 "
                        f"{after_space} {direction_ko[after_side]}으로 변경되었습니다.")
        else:
            sentence = f"{focus.label} 출입 연결이 {before_space}에서 {after_space}로 변경되었습니다."
    reason = "SUPPORTED_DRAWING_RELATION_DELTA" if status == "SUPPORTED" else "MANUAL_GRAPH_REQUIRES_DRAWING_GROUNDING"
    return AccessContextChange(status, focus.label, before_space, after_space,
                               before_side, after_side, sentence, reason)
