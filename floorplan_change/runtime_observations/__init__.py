"""Generate existing observations from the current PDF, not research result files."""
from copy import deepcopy
from floorplan_change.performance import measured,stage

import hashlib,json
from pathlib import Path
import cv2,numpy as np,pymupdf
from backend.geometry import space_grounding_geometry as geom
from floorplan_change.space_symbol_library import match_space_symbols
from floorplan_change.circular_symbol_library import match_circular_symbols,load_library
from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.circular_symbol_map import build_circular_symbol_map
from floorplan_change.circular_symbol_ontology import enrich_circular_symbol_map
from floorplan_change.unified_symbol_map import build_unified_symbol_map
from .frozen_rules import RULES
from .vendor import boundary,guides,circle_mask,stage1
from .boundary_selection import select_layer
from .vendor.closed_guards import closed_outline_guards


def observation_revision():
    """Cache identity covers source algorithms, rules and public symbol templates."""
    root=Path(__file__).resolve().parents[2]
    paths=list(Path(__file__).parent.rglob('*.py'))
    paths += [root/name for name in ('backend/geometry/space_grounding_geometry.py',
        'floorplan_change/constraint_fusion/spaces.py','floorplan_change/constraint_fusion/rules.py',
        'floorplan_change/space_symbol_library.py','floorplan_change/circular_symbol_library.py',
        'floorplan_change/space_symbol_ontology.py','floorplan_change/circular_symbol_ontology.py',
        'floorplan_change/circular_symbol_map.py','floorplan_change/unified_symbol_map.py',
        'ontology/schemas/fpue_understanding_v0_5.ttl')]
    paths += [p for p in (root/'ontology/public').rglob('*') if p.suffix in ('.json','.png','.ttf','.otf')]
    return hashlib.sha256(b''.join(_revision_file(str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in sorted(paths))).hexdigest()


from functools import lru_cache
@lru_cache(maxsize=128)
def _revision_file(path,mtime,size):return hashlib.sha256(Path(path).read_bytes()).digest()

def protocol():
    folder=Path(__file__).parent/'vendor'
    return dict(legacy_geometry_code=str(folder/'geometry.py'),legacy_ctx_code=str(folder/'ctx.py'),
        existing_interface_code=str(folder/'interface.py'),floor_rules=deepcopy(RULES['floor_rules']),ctx_rules=deepcopy(RULES['ctx_rules']))

def divider_segments(drawings):
    # Same visible-source input filter as existing frame-exclusion _page_paths.
    return [(i,j,item,path) for i,path in enumerate(drawings)
        if path['color'] is not None and path['width'] is not None and path['width']>0
        for j,item in enumerate(path['items']) if item[0]=='l']

def prepare(frame,data):
    if hashlib.sha256(data).hexdigest()!=frame.source_sha256:raise ValueError('Runtime PDF/frame mismatch')
    try:
        revision=observation_revision()
        value=_prepare(frame,data)
        value['_observation_revision']=revision
        return value
    except Exception as exc:
        # Observation failure cannot gate the independent geometric detector.
        return dict(frame_id=frame.frame_id,unified=dict(version='unified_symbol_map/1',frame=frame.metadata(),
            observations=[],counts=dict(observations=0,space_observations=0,circular_observations=0,space_review_candidates=0,circular_review_candidates=0)),
            opening=dict(frame=frame.metadata(),opening_families=[],code_context_relations=[],closed_outline_query_guards=[]),
            boundary=None,raw={'segments':[]},cad={'selected':[]},pairs=[],
            errors=[dict(stage='RUNTIME_OBSERVATION_GENERATION',type=type(exc).__name__,error=str(exc))],
            provenance=dict(mode='CURRENT_UPLOADED_PDF_FAILED',source_sha256=frame.source_sha256,saved_observations_loaded=False,thresholds_changed=False))

@measured('unified_map_and_boundaries')
def _prepare(frame,data):
    if hashlib.sha256(data).hexdigest()!=frame.source_sha256:raise ValueError('Runtime PDF/frame mismatch')
    if frame.pdf_metadata is None:raise ValueError('Runtime observations require a PDF frame')
    with pymupdf.open(stream=data,filetype='pdf') as doc:
        page=doc[frame.page_index];drawings=page.get_drawings()
        matrix=frame.pdf_metadata.page_to_native.matrix
        vector=geom.vector_observations(page,matrix,drawings=drawings)
    frames=[dict(frame_id=frame.frame_id,frame_role=frame.role,coordinate_id=frame.native_coordinate.coordinate_id,
        label_frame_observation_id=frame.frame_id+':'+r['id'],bbox=r['bbox'],source_path_id=frame.frame_id+':'+r['path_id']) for r in vector['rectangles']]
    graph=dict(frame_id=frame.frame_id,role=frame.role,coordinate_id=frame.native_coordinate.coordinate_id,
        source_sha256=frame.source_sha256,page_index=frame.page_index,boxed_label_observations={'frames':frames})
    library=Path(__file__).resolve().parents[2]/'ontology/public'
    spatial=match_space_symbols(frame,graph,library/'space_symbol_library.json')
    circles=[dict(id=frame.frame_id+':'+s['id'],frame_id=frame.frame_id,frame_role=frame.role,
        coordinate_id=frame.native_coordinate.coordinate_id,bbox_native=s['bbox'],center_native=s['center'],
        source_path_id=frame.frame_id+':'+s['path_id']) for s in vector['symbols']]
    inventory={k:frame.metadata()[k] for k in ('frame_id','source_sha256','role','page_index','render_scale')}
    inventory.update(coordinate_id=frame.native_coordinate.coordinate_id,circles=circles)
    full=match_circular_symbols(frame,inventory,library/'circular_symbol_library.json')
    _,samples=load_library(library/'circular_symbol_library.json')
    segments=divider_segments(drawings)
    excluded=deepcopy(full);excluded['method']='PDF_RENDERED_FRAME_EXCLUSION_MASKED_CCORR_V1'
    excluded['experiment_rule_sha256']=hashlib.sha256(json.dumps(RULES['circle_mask_rule'],sort_keys=True).encode()).hexdigest()
    mask_failures=[]
    for position,(circle,baseline) in enumerate(zip(circles,full['matches'])):
        try:
            _,crops=frame_crops(frame,circle)
            masks,_=circle_mask.frame_masks(frame,circle,drawings,segments,RULES['circle_mask_rule'])
            types,_=circle_mask.rank_component(circle_mask._ink(crops['lower']),masks['lower_64x32'],samples,'TYPE')
            numbers,_=circle_mask.rank_component(circle_mask._ink(crops['upper']),masks['upper_64x32'],samples,'NUMBER')
            value=circle_mask.combine(baseline,types,numbers)
        except ValueError as exc:
            # Unsupported geometry is not silently replaced with another recognizer.
            empty=dict(value_rankings=[],margin=None)
            value=circle_mask.combine(baseline,empty,empty)
            mask_failures.append(dict(observation_id=circle['id'],error=str(exc)))
        excluded['matches'][position]=value
    circular=enrich_circular_symbol_map(build_circular_symbol_map(full,excluded))
    unified=build_unified_symbol_map(spatial,circular)
    labels=[o for o in unified['observations'] if o['kind']=='SPACE_NAME' and o['review_candidate']]
    height=float(np.median([o['geometry']['native']['height'] for o in labels])) if labels else frame.height/100
    settings=geom.Settings();raster=geom.raster_observations(cv2.cvtColor(frame.image,cv2.COLOR_BGR2GRAY),[],height,settings)
    lines,line_audit=geom.merge_lines([dict(s,layer='') for s in vector['segments']],raster,height,settings)
    pairs,pair_audit=geom.pair_boundaries(lines,raster,height,settings)
    by_line={r['id']:r for r in lines}
    for i,p in enumerate(pairs):
        p['candidate_id']=f'{frame.frame_id}:stage1:pair:{i:05d}'
        p['source_segment_ids']=sorted({sid for lid in p['boundary_ids'] for sid in by_line[lid]['source_ids']})
    for s in vector['segments']:s['canonical_source_id']=stage1.source_alias(frame.frame_id,s)
    cad=stage1.cad_candidates(drawings,matrix,frame,boundary,guides,RULES['boundary_rules'],RULES['guide_rules'])
    symbols=[dict(observation_id=o['observation_id'],kind=o['kind'],review_candidate=o['review_candidate'],
        geometry_native=o['geometry']['native']) for o in unified['observations']]
    try:layer=select_layer(frame.metadata(),vector['segments'],{'pairs':pairs},symbols,cad,{'families':[]})
    except ValueError as exc:
        layer=None;mask_failures.append(dict(stage='BOUNDARY_OBSERVATIONS',error=str(exc)))
    guards=closed_outline_guards(vector['segments'],layer,height,set()) if layer else []
    # Reuse the existing layer-independent opening observer. Its source-backed
    # gap hypotheses are revalidated by the unchanged CTX portal constraints.
    walls=geom.group_walls(pairs,frame.frame_id,height)
    gaps,arcs=geom.opening_observations(walls,lines,vector['arcs'],raster,height,settings,frame.frame_id)
    arc_index={a['id']:a for a in vector['arcs']};families=[]
    for gap in gaps:
        if not gap['arc']:continue
        arc=arc_index[gap['arc']['arc_id']]
        fid=gap['id'];sid=frame.frame_id+':'+arc['path_id']+':item:'+arc['id'].rsplit(':curve:',1)[1]
        span=dict(span_id=fid+':span',endpoints_native=geom.axis_points(gap['axis'],gap['normal'],gap['start'],gap['end']),
            span_native_px=gap['width_px'],status='UNREVALIDATED_SOURCE_GAP_HYPOTHESIS')
        families.append(dict(family_id=fid,spans=[span],active_span_id=None,span_status='UNREVALIDATED_SOURCE_GAP',
            arc_provenance=dict(source_primitive_ids=[sid],source_path_ids=[frame.frame_id+':'+arc['path_id']]),
            observed_leaf_alternatives=[],original_gap_observation=gap))
    packet=dict(frame_id=frame.frame_id,unified=unified,opening=dict(frame=frame.metadata(),opening_families=families,
        code_context_relations=[],closed_outline_query_guards=guards),raw=dict(frame=frame.metadata(),segments=vector['segments']),
        boundary=layer,cad=cad,pairs=pairs,errors=mask_failures,
        provenance=dict(mode='CURRENT_UPLOADED_PDF',saved_observations_loaded=False,source_sha256=frame.source_sha256,
            algorithms='Existing vector extraction, library matching, boundary selection and CTX functions',
            thresholds_changed=False,line_filter=line_audit,pair_filter=pair_audit))
    return packet
