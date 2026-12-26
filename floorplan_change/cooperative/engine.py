"""Live FSCD fusion: correspondence creates changes; semantics never erases raw geometry."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from floorplan_change import run_pipeline
from floorplan_change.integrated.engine import compare as baseline_compare, default_config, digest, save_result, marked
from floorplan_change.integrated.assets import ROOT, Understanding, read
from floorplan_change.integrated.native import NativeIndex
from .common import RULES,VisualEvidence,project_bbox
from .context import ensure_context
from .observations import build_anchors,public_anchor
from .correspondence import match_anchors
from .discovery import anchor_changes,native_text_changes,recheck_raw_text,closed_guard_movements,unmatched_observations
from .events import fuse_events


def load_baseline(reference,target,sources,config):
    """A source/config-verified replay cache; geometry still runs on current PDFs."""
    candidates=[]
    for path in (ROOT/'comparison_validation/final_integration_v1/run_06').glob('*/result.json'):
        value=read(path)
        if (value['reference_frame']['frame_id'],value['target_frame']['frame_id'])!=(reference.frame_id,target.frame_id):continue
        if digest(value['config'])!=digest(asdict(config)):continue
        candidates.append((path,value))
    if len(candidates)==1:
        path,base=candidates[0]
        geometry=run_pipeline(reference,target,config=config)
        if digest(geometry['changes'])==digest(base['changes']) and np.allclose(
            geometry['alignment_result'].reference_to_target.matrix,base['alignment']['matrix_r2t'],atol=1e-8,rtol=0):
            return deepcopy(base),geometry,{'status':'EXACT_FRAME_CONFIG_CACHE_WITH_CURRENT_GEOMETRY_REPLAY','path':str(path)}
    base,geometry=baseline_compare(reference,target,sources,config=config)
    return base,geometry,{'status':'LIVE_EXISTING_ENGINE_EXECUTED'}


def understand_reference(frame,source):
    from research_tools.final_integration.baseline import subject_roi
    u=Understanding(frame)
    if u.unified:ensure_context(u,source,subject_roi(u.unified))
    return u


def compare(reference,target,sources,*,config=None,understanding=None,semantic_enabled=True,output_dir=None,fusion_enabled=True):
    start=time.perf_counter();cfg=config or default_config(target)
    base,geometry,replay=load_baseline(reference,target,sources,cfg)
    raw_digest=digest(base['events']);change_digest=digest(geometry['changes'])
    if not fusion_enabled:return base,geometry
    try:
        for frame,source in zip((reference,target),sources,strict=True):
            if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=frame.source_sha256:
                raise ValueError('Original PDF source does not match its drawing frame')
        if understanding is not None and understanding.frame.frame_id!=reference.frame_id:
            raise ValueError('Reference understanding frame mismatch')
        u=understanding or Understanding(reference)
        poly=np.asarray(geometry['requested_roi'].polygon)*[target.width-1,target.height-1]+.5
        indices=[NativeIndex(f,s,geometry['alignment_result'],poly) for f,s in zip((reference,target),sources)]
        u.add_local_composites(indices[0])
        from research_tools.final_integration.baseline import subject_roi
        reference_roi=subject_roi(u.unified) if u.unified else project_bbox([*poly.min(axis=0),*poly.max(axis=0)],geometry['alignment_result'].target_to_reference.matrix)
        context=ensure_context(u,sources[0],reference_roi)
        ra=build_anchors(reference,indices[0],u);ta=build_anchors(target,indices[1])
        visual=VisualEvidence(geometry)
        pairs,unmatched_ref,unmatched_target=match_anchors(ra,ta,u,geometry['alignment_result'],visual)
        cache=base.get('text_observation_evidence',{}).get('cache_path')
        ocr=read(cache)['observations'] if cache and Path(cache).exists() else []
        if any(o['frame_id'] not in (reference.frame_id,target.frame_id) for o in ocr):raise ValueError('OCR frame mismatch')
        symbol_proposals,symbol_audit=anchor_changes(reference,target,pairs,ra,ta,u,geometry['alignment_result'],visual,indices,ocr)
        text_proposals,text_audit=native_text_changes(reference,target,indices,ocr,geometry['alignment_result'],visual,u,ra,ta,pairs)
        raw_text_audit=recheck_raw_text(base,visual,text_audit)
        from floorplan_change.integrated.assets import opening_for_frame
        radius=float(np.median([a['radius'] for a in ra if a['radius']])) if any(a['radius'] for a in ra) else u.h
        movement_proposals,movement_audit=closed_guard_movements(reference,target,[u.opening,opening_for_frame(target)],u,
            geometry['alignment_result'],visual,radius)
        unmatched_proposals=unmatched_observations(reference,target,ra,ta,unmatched_ref,unmatched_target,u,
            geometry['alignment_result'],visual)
        proposals=symbol_proposals+text_proposals+movement_proposals+unmatched_proposals
        events,interpretations,rows,assignments=fuse_events(base,proposals,pairs,ra,ta,text_audit,raw_text_audit,
            geometry,reference,target,u,visual)
        if not semantic_enabled:
            from floorplan_change.ui.event_view import customer_rows
            for item in interpretations:
                item['room_name']='';item['element_type']=''
                item['description_ko']='대응 원본 관측의 변경 후보입니다. 공간·객체 설명 표시가 꺼져 있습니다.'
                item['customer_description_ko']=item['description_ko']
            rows=customer_rows(events,interpretations,(reference.page_index+1,target.page_index+1))
        payload={**base,'version':'fscd-cooperative-change/1','events':events,'interpretations':interpretations,'rows':rows,
            'raw_events':deepcopy(base['events']),'raw_interpretations':deepcopy(base['interpretations']),
            'raw_candidate_assignments':assignments,'discovery_proposals':proposals,'correspondences':pairs,
            'unmatched_reference_observations':unmatched_ref,'unmatched_target_observations':unmatched_target,
            'observation_bundles':{'reference':[public_anchor(a) for a in ra],'target':[public_anchor(a) for a in ta]},
            'fusion_reassessment':{'symbols_and_parts':symbol_audit,'native_text':text_audit,'raw_text':raw_text_audit,
                                    'movement_hypotheses':movement_audit},
            'reference_context_generation':context,'reference_understanding':u.summary(),'baseline_replay':replay,
            'fusion_rules':RULES,'contract':{'raw_candidate_digest_before':raw_digest,'raw_candidate_digest_after':digest(base['events']),
                'raw_geometry_digest_before':change_digest,'raw_geometry_digest_after':digest(geometry['changes']),
                'raw_geometric_records_suppressed':0,'raw_candidates_preserved':True,
                'representative_numbers_are_not_raw_candidate_deletion':True,'TBox_used':False,'target_CTX_required':False},
            'metrics':{**base['metrics'],'raw_legacy_events':len(base['events']),'fused_events':len(events),
                'accepted_anchor_pairs':sum(p['status']=='ACCEPTED_CORRESPONDENCE_CANDIDATE' for p in pairs),
                'ambiguous_anchor_pairs':sum(p['status']!='ACCEPTED_CORRESPONDENCE_CANDIDATE' for p in pairs),
                'symbol_change_proposals':len(symbol_proposals),'native_text_change_proposals':len(text_proposals),
                'movement_proposals':len(movement_proposals),
                'unmatched_observation_proposals':len(unmatched_proposals),
                'reading_disagreements_retained':sum(r['status']=='READING_DISAGREEMENT_RETAINED_NOT_CHANGE_EVENT' for r in raw_text_audit),
                'space_explained_events':sum(bool(v.get('room_name')) for v in interpretations),
                'object_explained_events':sum(bool(v.get('facets')) for v in interpretations),'elapsed_seconds':time.perf_counter()-start}}
        assert digest(payload['raw_events'])==raw_digest and digest(payload['changes'])==change_digest
        if output_dir:save_result(payload,geometry,reference,target,output_dir)
        return payload,geometry
    except Exception as exc:
        base['cooperative_failure']={'type':type(exc).__name__,'message':str(exc),'raw_candidates_retained':True}
        if output_dir:save_result(base,geometry,reference,target,output_dir)
        return base,geometry
