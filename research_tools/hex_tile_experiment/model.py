"""Exact source-linked tessellation and movement queries in Native coordinates."""
from collections import Counter, defaultdict
import heapq
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, mapping
from shapely.strtree import STRtree


EPS = 1e-7
RULE = {"version": "hex-vs-square-local/1", "scale_factors": [1, 2, 4],
        "origin_phases": [[0,0], [.5,0], [0,.5], [.5,.5]],
        "origin_phase_unit": "EQUAL_AREA_SQUARE_SIDE_IN_NATIVE_AXES",
        "grid_axis_rotation_degrees": 0,
        "boundary_contact_epsilon_native_px": EPS,
        "edge_rule": "POSITIVE_LENGTH_SHARED_EDGE; CONNECTOR_VETO_USES_ORIGINAL_VECTOR_GEOMETRY",
        "connection_states": ["BLOCKED", "GATED", "AMBIGUOUS", "MODEL_CLEAR"],
        "movement_clearance": "FROZEN_VECTOR_NUMERICAL_CLEARANCE",
        "whole_tile_ablation": "TILE_FOOTPRINT_INTERSECTION_CONSERVATIVELY_OCCUPIES_WHOLE_CELL"}


class Sources:
    def __init__(self, groups):
        self.groups = groups
        self.geometries = {}
        self.ids = {}
        self.index = {}
        for name, records in groups.items():
            pairs = [(uid, geom) for uid, geom in records if not geom.is_empty]
            self.ids[name] = [uid for uid, _ in pairs]
            self.geometries[name] = np.asarray([geom for _, geom in pairs], dtype=object)
            self.index[name] = STRtree(self.geometries[name])

    def hits(self, name, shapes):
        out = [[] for _ in shapes]
        left, right = self.index[name].query(shapes, predicate="intersects")
        for i, j in zip(left, right):
            out[i].append(self.ids[name][j])
        return out

    def pointed_intersections(self, name, shapes):
        out = [[] for _ in shapes]
        left, right = self.index[name].query(shapes, predicate="intersects")
        parts = shapely.intersection(np.asarray(shapes, dtype=object)[left], self.geometries[name][right])
        for i, j, length, area in zip(left, right, shapely.length(parts), shapely.area(parts)):
            out[i].append({"source_id": self.ids[name][j], "intersection_length_native_px": float(length) if area <= EPS else None,
                           "intersection_area_native_px_sq": float(area), "contact_only": bool(length <= EPS and area <= EPS)})
        return out

    def connector_hits(self, connectors, clearance):
        # Buffer the query connector, the same numerical convention used by
        # EvidenceRouting.contacts. Original blockers and their IDs are untouched.
        probes = shapely.buffer(np.asarray(connectors, dtype=object), clearance, quad_segs=16)
        return {k: self.hits(k, probes) for k in ("hard", "ambiguous", "gate")}


def disposition(hard, ambiguous, gates, allow_gate=None):
    remaining = [g for g in gates if g != allow_gate]
    if hard:
        return "BLOCKED"
    if remaining:
        return "GATED"
    if ambiguous or (allow_gate is not None and allow_gate in gates):
        return "AMBIGUOUS"
    return "MODEL_CLEAR"


def tile_geometry(kind, origin, size, case_bounds):
    """Use integer coordinates for shared hex vertices to make edge equality exact."""
    x, y = origin
    lo_x, lo_y, hi_x, hi_y = case_bounds
    if kind == "square":
        xlo, xhi = math.floor((lo_x-x)/size)-1, math.ceil((hi_x-x)/size)+1
        ylo, yhi = math.floor((lo_y-y)/size)-1, math.ceil((hi_y-y)/size)+1
        for i in range(xlo, xhi+1):
            for j in range(ylo, yhi+1):
                vertices = [(x+a*size,y+b*size) for a,b in ((i,j),(i+1,j),(i+1,j+1),(i,j+1))]
                yield (i,j), [x+(i+.5)*size,y+(j+.5)*size], Polygon(vertices)
        return
    side = size * math.sqrt(2/(3*math.sqrt(3)))
    dx, dy = math.sqrt(3)*side/2, side/2
    # Align unperturbed central points to the original square center origin.
    x, y = x+size/2, y+size/2
    rlo, rhi = math.floor((lo_y-y)/(3*dy))-2, math.ceil((hi_y-y)/(3*dy))+2
    for r in range(rlo, rhi+1):
        qlo = math.floor(((lo_x-x)/dx-r)/2)-2
        qhi = math.ceil(((hi_x-x)/dx-r)/2)+2
        for q in range(qlo, qhi+1):
            i, j = 2*q+r, 3*r
            offsets = [(0,-2),(1,-1),(1,1),(0,2),(-1,1),(-1,-1)]
            vertices = [(x+(i+a)*dx,y+(j+b)*dy) for a,b in offsets]
            yield (q,r), [x+i*dx,y+j*dy], Polygon(vertices)


def tile_id(kind, ij):
    return f"{kind}:{ij[0]}:{ij[1]}"


class TilePatch:
    def __init__(self, kind, size, phase, origin, region, metrics_region, sources, clearance):
        self.kind, self.size, self.phase = kind, size, phase
        self.region, self.metrics_region, self.sources, self.clearance = region, metrics_region, sources, clearance
        self.origin = [origin[i]+phase[i]*size for i in range(2)]
        self.cells = {}
        for ij, center, geom in tile_geometry(kind, self.origin, size, region.bounds):
            clipped = geom.intersection(region)
            if clipped.area > EPS:
                self.cells[ij] = {"tile_id": tile_id(kind, ij), "center_native": center,
                                  "clipped": clipped, "full": geom, "complete": abs(clipped.area-geom.area)<EPS,
                                  "center_inside": region.covers(Point(center))}
        self.keys = list(self.cells)
        self.center_points = [Point(self.cells[k]["center_native"]) for k in self.keys]
        self.clipped = [self.cells[k]["clipped"] for k in self.keys]
        self.cell_index = STRtree(self.clipped)
        center_hard = sources.hits("hard", shapely.buffer(self.center_points, clearance, quad_segs=16))
        footprint_hard = sources.hits("hard", shapely.buffer(self.clipped, clearance, quad_segs=16))
        self.center_hard = dict(zip(self.keys, center_hard))
        self.footprint_hard = dict(zip(self.keys, footprint_hard))
        self.edges = []
        self.seams = []
        neighbors = [(1,0),(0,1)] if kind == "square" else [(1,0),(0,1),(-1,1)]
        connectors = []
        for ij, tile in self.cells.items():
            for a,b in neighbors:
                key = (ij[0]+a,ij[1]+b)
                nxt = self.cells.get(key)
                if nxt is None:
                    continue
                # The seam is measured from the original full polygons. Clipping
                # afterwards avoids numerical pseudo-gaps from separate clipping.
                seam = tile["full"].boundary.intersection(nxt["full"].boundary).intersection(region)
                if seam.length <= EPS:
                    continue
                connector = LineString([tile["center_native"],nxt["center_native"]])
                inside = tile["center_inside"] and nxt["center_inside"]
                self.edges.append({"a": ij, "b": key, "centers_inside": inside,
                                   "metric_interior": inside and metrics_region.covers(connector)})
                connectors.append(connector)
                self.seams.append(seam)
        self.connector_hits = sources.connector_hits(connectors, clearance)
        self.connectors = connectors
        for index, edge in enumerate(self.edges):
            a, b = edge["a"], edge["b"]
            h = {k: self.connector_hits[k][index] for k in self.connector_hits}
            edge["center_only"] = "BLOCKED" if self.center_hard[a] or self.center_hard[b] else "MODEL_CLEAR"
            edge["whole_tile"] = "BLOCKED" if self.footprint_hard[a] or self.footprint_hard[b] else "MODEL_CLEAR"
            edge["exact"] = disposition(h["hard"], h["ambiguous"], h["gate"])

    def statistics(self):
        measured = [r for r in self.edges if r["metric_interior"]]
        stats = {"tiles": len(self.cells), "interior_neighbor_edges": len(measured),
                 "exact_state_counts": dict(Counter(r["exact"] for r in measured))}
        for tag in ("center_only", "whole_tile"):
            stats[tag] = {
                "blocked_vector_reported_open": sum(r[tag]=="MODEL_CLEAR" and r["exact"]=="BLOCKED" for r in measured),
                "gated_vector_reported_open": sum(r[tag]=="MODEL_CLEAR" and r["exact"]=="GATED" for r in measured),
                "ambiguous_vector_reported_open": sum(r[tag]=="MODEL_CLEAR" and r["exact"]=="AMBIGUOUS" for r in measured),
                "clear_vector_reported_blocked": sum(r[tag]=="BLOCKED" and r["exact"]=="MODEL_CLEAR" for r in measured),
            }
        return stats

    def anchor(self, point):
        p = Point(point)
        candidates = [self.keys[i] for i in self.cell_index.query(p, predicate="intersects")
                      if self.cells[self.keys[i]]["center_inside"]]
        if not candidates:
            return None
        return min(candidates, key=lambda k: (math.dist(point,self.cells[k]["center_native"]), k))

    def graph_path(self, sample, method, allow_gate=None, max_detour_ratio=None):
        """Classify path availability while retaining ambiguity and attachment state."""
        probes = sample["points_native"]
        region = Polygon(sample["query_window_native"])
        endpoints = [self.anchor(p) for p in probes]
        if None in endpoints:
            return {"status": "UNATTACHED", "reason": "NO_IN_SCOPE_CENTER_FOR_ENDPOINT", "shape_path": []}
        attachment = [LineString([p, self.cells[k]["center_native"]]) for p,k in zip(probes,endpoints)]
        if any(not region.buffer(EPS).covers(line) for line in attachment):
            return {"status": "UNATTACHED", "reason": "ATTACHMENT_OUTSIDE_QUERY_WINDOW", "shape_path": []}
        attachment_hits = self.sources.connector_hits(attachment, self.clearance)
        details = [disposition(*(attachment_hits[k][i] for k in ("hard","ambiguous","gate")), allow_gate) for i in range(2)]
        if method == "exact" and any(s in ("BLOCKED","GATED") for s in details):
            return {"status": "UNATTACHED", "reason": "ENDPOINT_ATTACHMENT_HARD_OR_GATED", "attachment_states": details, "shape_path": []}
        if method in ("center_only","whole_tile"):
            state = self.center_hard if method=="center_only" else self.footprint_hard
            if any(state[k] for k in endpoints):
                return {"status": "UNATTACHED", "reason": "ENDPOINT_CELL_OCCUPIED", "shape_path": []}
        network = defaultdict(list)
        for idx, (edge, connector) in enumerate(zip(self.edges, self.connectors)):
            if not edge["centers_inside"] or not region.covers(connector):
                continue
            if method == "exact":
                status = disposition(*(self.connector_hits[g][idx] for g in ("hard","ambiguous","gate")), allow_gate)
            else:
                status = edge[method]
            if status in ("BLOCKED","GATED"):
                continue
            a, b = edge["a"], edge["b"]
            network[a].append((b, status, connector.length))
            network[b].append((a, status, connector.length))
        limit = math.inf if max_detour_ratio is None else math.dist(*probes) * max_detour_ratio
        start, stop = endpoints
        start_length, finish_length = (line.length for line in attachment)
        for strict in (True, False):
            if strict and method=="exact" and "AMBIGUOUS" in details:
                continue
            previous = {start: None}
            lengths = {start:start_length}
            queue = [(start_length,start)]
            while queue:
                total, cursor = heapq.heappop(queue)
                if total != lengths[cursor] or total+finish_length > limit+EPS:
                    continue
                if cursor == stop:
                    chain = [cursor]
                    while previous[cursor] is not None:
                        cursor = previous[cursor]
                        chain.append(cursor)
                    chain.reverse()
                    return {"status": "MODEL_REACHABLE" if strict else "CONDITIONAL_REACHABLE",
                            "attachment_states": details if method=="exact" else None,
                            "tile_ids": [self.cells[key]["tile_id"] for key in chain],
                            "length_native_px": total+finish_length,
                            "length_limit_native_px": None if max_detour_ratio is None else limit,
                            "shape_path": [probes[0], *[self.cells[key]["center_native"] for key in chain], probes[1]]}
                for neighbor,state,length in network[cursor]:
                    new = total+length
                    if new >= lengths.get(neighbor,math.inf) or strict and state=="AMBIGUOUS":
                        continue
                    previous[neighbor] = cursor
                    lengths[neighbor] = new
                    heapq.heappush(queue,(new,neighbor))
        return {"status": "NO_LOCAL_ROUTE", "attachment_states": details if method=="exact" else None,
                "length_limit_native_px": None if max_detour_ratio is None else limit, "shape_path": []}

    def records(self, references):
        """Export per-tile source intersections and the two separate edge relations."""
        cells = []
        for i, key in enumerate(self.keys):
            cell = self.cells[key]
            cells.append({"tile_id": cell["tile_id"], "center_native": cell["center_native"],
                          "polygon_native": list(map(list,cell["clipped"].exterior.coords)),
                          "complete_tile": cell["complete"], "center_in_query_scope": cell["center_inside"]})
        for name in references:
            for cell,hits in zip(cells,self.sources.pointed_intersections(name,self.clipped)):
                cell[name] = hits
        seam_hits = {name:self.sources.pointed_intersections(name,self.seams) for name in ("hard","ambiguous","gate")}
        edges = []
        for i, edge in enumerate(self.edges):
            edges.append({
                "tile_ids": [self.cells[edge[k]]["tile_id"] for k in ("a","b")],
                "adjacent": True, "shared_edge_native_px": self.seams[i].length,
                "shared_edge_native": mapping(self.seams[i]),
                "shared_edge_intersections": {k:v[i] for k,v in seam_hits.items()},
                "connector_points_native": list(map(list,self.connectors[i].coords)),
                "connector_source_hits": {k:v[i] for k,v in self.connector_hits.items()},
                "connector_state": edge["exact"] if edge["centers_inside"] else "OUTSIDE_QUERY_ENDPOINT",
                "center_only_ablation": edge["center_only"], "whole_tile_ablation": edge["whole_tile"],
            })
        return {"tiles": cells, "neighbor_relations": edges}
