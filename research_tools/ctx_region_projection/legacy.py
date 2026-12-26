"""Execute explicit, unchanged AST slices of existing CTX/floor functions only."""
import ast
import copy
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from shapely import contains_xy, set_precision
from shapely.geometry import Point, LineString, Polygon, shape
from shapely.ops import polygonize, unary_union


def functions(path):
    return {n.name: n for n in ast.parse(Path(path).read_text(encoding='utf-8-sig')).body
            if isinstance(n, ast.FunctionDef)}


def load(protocol):
    env = dict(np=np, cv2=cv2, math=math, ndimage=ndimage, contains_xy=contains_xy,
               set_precision=set_precision, Point=Point, LineString=LineString, Polygon=Polygon,
               shape=shape, polygonize=polygonize, unary_union=unary_union)
    geometry = functions(protocol['legacy_geometry_code'])
    ctx = functions(protocol['legacy_ctx_code'])
    names = ('pixel', 'native', 'inmask', 'build_floor')
    nodes = [copy.deepcopy(geometry[n]) for n in names]
    nodes += [copy.deepcopy(ctx[n]) for n in ('portal_span', 'components_at_label', 'source_ids')]
    analyze = copy.deepcopy(ctx['analyze'])
    # Stop after the original CTX components/record dictionary. Never execute
    # its label geodesic, circulation attachment, route or space-pair sections.
    stop = next(i for i, n in enumerate(analyze.body)
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'contexts' for t in n.targets)) + 1
    original = analyze.body[:stop]
    analyze.name = 'ctx_components_only'
    analyze.body = original + [ast.parse("return dict(components=components, contexts=contexts, portals=portals, context_mask=context_mask, cut=cut, window_mask=window_mask, window_constraints=window_constraints, window_union=window_union, count=count)").body[0]]
    nodes.append(analyze)
    probe = next(copy.deepcopy(n) for n in ctx['analyze'].body
                 if isinstance(n, ast.FunctionDef) and n.name == 'probe')
    nodes.append(probe)
    interface = functions(protocol['existing_interface_code'])
    nodes.extend(copy.deepcopy(interface[n]) for n in ('kind', 'interface'))
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(tree, '<existing-ctx-functions-only>', 'exec'), env)
    manifest = {
        'floor_functions': list(names),
        'ctx_functions': ['portal_span', 'components_at_label', 'source_ids', 'analyze through contexts assignment', 'analyze.probe'],
        'interface_functions': ['kind', 'interface'],
        'ctx_original_statement_count': stop,
        'ctx_original_ast_sha256': hashlib.sha256(ast.dump(ast.Module(body=original, type_ignores=[]), include_attributes=False).encode()).hexdigest(),
        'executed_slice_source': ast.unparse(tree),
        'route_sections_executed': False, 'new_fit_or_detection_functions_executed': False,
    }
    return env, manifest
