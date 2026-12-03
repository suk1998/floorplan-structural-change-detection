"""Experimental PDF geometry helpers; coordinates are pixel edges."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def map_points(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def clip_segment(a, b, polygon):
    """Clip a segment against a simple, possibly concave polygon."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    direction = b - a
    cross = lambda x, y: x[0] * y[1] - x[1] * y[0]
    cuts = [0.0, 1.0]
    for p, q in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = q - p
        denominator = cross(direction, edge)
        if abs(denominator) < 1e-12:
            continue
        delta = p - a
        t, u = cross(delta, edge) / denominator, cross(delta, direction) / denominator
        if -1e-10 <= t <= 1 + 1e-10 and -1e-10 <= u <= 1 + 1e-10:
            cuts.append(float(np.clip(t, 0, 1)))
    cuts = sorted(set(cuts))
    contour = np.asarray(polygon, dtype=np.float32)
    parts = []
    for start, end in zip(cuts, cuts[1:]):
        if end - start < 1e-10:
            continue
        middle = a + direction * ((start + end) / 2)
        if cv2.pointPolygonTest(contour, tuple(map(float, middle)), False) >= 0:
            parts.append([list(a + direction * start), list(a + direction * end)])
    return parts


def flatten_curve(points, tolerance=0.25, depth=0):
    """Subdivide a cubic Bezier until its control polygon is close to its chord."""
    p = np.asarray(points, dtype=float)
    chord = p[3] - p[0]
    length = np.linalg.norm(chord)
    if length:
        distance = max(abs(chord[0] * (p[i, 1] - p[0, 1]) -
                           chord[1] * (p[i, 0] - p[0, 0])) / length for i in (1, 2))
        # Control points can extend beyond the chord, even if collinear.
        projection = [np.dot(p[i] - p[0], chord) / (length * length) for i in (1, 2)]
        distance = max(distance, max(0., -min(projection), max(projection) - 1.) * length)
    else:
        distance = max(np.linalg.norm(p[i] - p[0]) for i in (1, 2))
    if distance <= tolerance:
        return [p[0].tolist(), p[3].tolist()]
    if depth >= 20:
        raise ValueError("Bezier subdivision did not reach the requested tolerance")
    a, b, c = (p[0] + p[1]) / 2, (p[1] + p[2]) / 2, (p[2] + p[3]) / 2
    d, e = (a + b) / 2, (b + c) / 2
    middle = (d + e) / 2
    return (flatten_curve([p[0], a, d, middle], tolerance, depth + 1)[:-1] +
            flatten_curve([middle, e, c, p[3]], tolerance, depth + 1))


def support_difference(reference, target, roi, tolerance=1):
    """Compare independently derived centerline supports, not rendered visibility."""
    if reference.shape != target.shape or reference.shape != roi.shape:
        raise ValueError("Support and ROI shapes must match")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1,) * 2)
    near_ref = cv2.dilate(reference.astype(np.uint8), kernel).astype(bool)
    near_target = cv2.dilate(target.astype(np.uint8), kernel).astype(bool)
    return reference & ~near_target & roi, target & ~near_ref & roi


def components(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return labels, [
        {"component": i, "bbox": [int(x), int(y), int(x + w), int(y + h)], "pixels": int(area)}
        for i, (x, y, w, h, area) in enumerate(stats) if i and area
    ]


def line_correspondences(reference, target, tolerance=0.75):
    """Find endpoint-compatible line pairs without claiming visual identity."""
    def eligible(observations):
        return [(o["observation_id"], np.asarray(o["comparison_clipped_segments"][0], dtype=float))
                for o in observations if o["primitive_type"] == "l"
                and len(o["comparison_clipped_segments"]) == 1]

    refs, tgts = eligible(reference), eligible(target)
    if not refs or not tgts:
        return []
    centers = np.asarray([points.mean(axis=0) for _, points in tgts])
    index = cKDTree(centers)
    links = []
    for rid, rpoints in refs:
        for ti in index.query_ball_point(rpoints.mean(axis=0), tolerance):
            tid, tpoints = tgts[ti]
            direct = np.linalg.norm(rpoints - tpoints, axis=1).max()
            reverse = np.linalg.norm(rpoints - tpoints[::-1], axis=1).max()
            error = float(min(direct, reverse))
            if error <= tolerance:
                links.append({"reference_observation_id": rid, "target_observation_id": tid,
                              "maximum_endpoint_error_px": error,
                              "endpoint_order": "REVERSED" if reverse < direct else "DIRECT"})
    ref_counts, tgt_counts = {}, {}
    for link in links:
        rid, tid = link["reference_observation_id"], link["target_observation_id"]
        ref_counts[rid] = ref_counts.get(rid, 0) + 1
        tgt_counts[tid] = tgt_counts.get(tid, 0) + 1
    for link in links:
        r, t = ref_counts[link["reference_observation_id"]], tgt_counts[link["target_observation_id"]]
        link["correspondence_status"] = ("ONE_TO_ONE" if r == t == 1 else
                                         "ONE_TO_MANY" if r > 1 and t == 1 else
                                         "MANY_TO_ONE" if r == 1 and t > 1 else "MANY_TO_MANY")
        link["visibility"] = "VISIBILITY_UNVERIFIED"
    return links
