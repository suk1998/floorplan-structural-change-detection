"""Integrated constrained fusion with raw-preserving fallbacks and optional semantics."""
from copy import deepcopy
from dataclasses import asdict
from floorplan_change.performance import measured,stage

import hashlib
from pathlib import Path
import time

import cv2
import numpy as np

from floorplan_change.cooperative.engine import load_baseline,default_config,marked as prior_marked
from floorplan_change.cooperative.common import RULES as PRIOR_RULES,VisualEvidence,project_bbox
from floorplan_change.cooperative.observations import build_anchors,public_anchor
from floorplan_change.cooperative.correspondence import match_anchors
from floorplan_change.cooperative.discovery import anchor_changes,recheck_raw_text,closed_guard_movements,unmatched_observations
from floorplan_change.cooperative.events import fuse_events
from floorplan_change.integrated.engine import digest
from floorplan_change.integrated.native import native_index as NativeIndex
from floorplan_change.integrated.assets import read,opening_for_frame
from floorplan_change.difference import difference_masks
from floorplan_change.constraint_fusion.spaces import ReliableUnderstanding,build_reference,target_model,understand_reference
from floorplan_change.constraint_fusion.constraints import constrain_cross_drawing,augment_saved_objects
from .relations import assign_objects
from floorplan_change.constraint_fusion.changes import digit_changes,wall_changes,connection_changes
from .presentation import present,export_csv
from .rules import RULES
from .observations import recheck_symbols
from .text import native_text_changes,guard_raw_readings
from .properties import reassess
from .numeric import recover_shifted_labels

def marked(image,payload,role,geometry=None):
    return prior_marked(image,{**payload,'rows':payload.get('viewer_rows',payload['rows'])},role,geometry)

def save_result(payload,g,reference,target,path):
    import json
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    (path/'result.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (path/'changes.csv').write_bytes(export_csv(payload['rows']))
    for frame,role in ((reference,'reference'),(target,'target')):
        (path/(role+'_changes.png')).write_bytes(cv2.imencode('.png',marked(frame.image,payload,role,g))[1].tobytes())
    np.savez_compressed(path/'difference_masks.npz',added=g['added_mask'],removed=g['removed_mask'],comparable=g['comparison_mask'])


def plain(value):
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items() if not k.startswith('_')}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,set):return sorted(value)
    return value


def raster_audit(g,cfg,proposals):
    ref,tgt=g['alignment_result'].aligned_reference,g['alignment_result'].target_image
    valid=g['comparison_mask'];raw_a,raw_r=difference_masks(ref,tgt,valid,cfg)
    # Before width and region filters: this is the original tolerant ink difference.
    ri=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)<cfg.ink_threshold;ti=cv2.cvtColor(tgt,cv2.COLOR_BGR2GRAY)<cfg.ink_threshold
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*cfg.pixel_tolerance+1,)*2)
    pre_a=ti & ~(cv2.dilate(ri.astype(np.uint8),kernel)>0) & (valid>0)
    pre_r=ri & ~(cv2.dilate(ti.astype(np.uint8),kernel)>0) & (valid>0)
    masks=dict(before_stroke_added=pre_a,before_stroke_removed=pre_r,before_region_added=raw_a,before_region_removed=raw_r,
        retained_added=g['added_mask']>0,retained_removed=g['removed_mask']>0)
    local=[]
    for p in proposals:
        x,y,a,b=p['target_geometry'][0]['bbox'];x,y=max(0,int(x)),max(0,int(y));a,b=min(tgt.shape[1],int(np.ceil(a))),min(tgt.shape[0],int(np.ceil(b)))
        local.append({'proposal_id':p['proposal_id'],'bbox':[x,y,a,b],'counts':{k:int(v[y:b,x:a].sum()) for k,v in masks.items()}})
    return dict(global_counts={k:int(v.sum()) for k,v in masks.items()},local_proposals=local,
        suppression_records=g['rejected_candidates'],config=asdict(cfg),original_masks_unchanged=True),masks


@measured('cooperative_fusion')
def compare(reference,target,sources,*,config=None,understanding=None,semantic_enabled=True,output_dir=None,fusion_enabled=True,constraints_enabled=True,baseline_provider=None):
    started=time.perf_counter();cfg=config or default_config(target)
    base,g,replay=(baseline_provider or load_baseline)(reference,target,sources,cfg);raw_digest=digest(base['events'])
    mask_before=hashlib.sha256(g['added_mask'].tobytes()+g['removed_mask'].tobytes()).hexdigest()
    if not fusion_enabled:
        payload=present(base,reference,target,semantic_enabled)
        if output_dir:save_result(payload,g,reference,target,output_dir)
        return payload,g
    try:
        for f,p in zip((reference,target),sources):
            if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=f.source_sha256:raise ValueError('Source/frame mismatch')
        u=ReliableUnderstanding(reference);u._source_pdf=str(sources[0])
        u,ctx,rm=build_reference(u)
        tu=ReliableUnderstanding(target);tu._source_pdf=str(sources[1]);tm=target_model(tu) if tu.unified and tu.opening else None
        poly=np.asarray(g['requested_roi'].polygon)*[target.width-1,target.height-1]+.5
        indices=[NativeIndex(f,p,g['alignment_result'],poly) for f,p in zip((reference,target),sources)]
        ra,ta=build_anchors(reference,indices[0],u),build_anchors(target,indices[1])
        original_anchors=deepcopy([[public_anchor(a) for a in rows] for rows in (ra,ta)])
        glyph_audit=[recheck_symbols(f,anchors) for f,anchors in zip((reference,target),(ra,ta))]
        augment_saved_objects(tu,tm,ta,indices[1])
        binding=[];ablation=[]
        for anchors,under,index,model in zip((ra,ta),(u,tu),indices,(rm,tm)):
            before,_=assign_objects(deepcopy(anchors),under,index,model,enabled=False)
            after,_=assign_objects(anchors,under,index,model,enabled=constraints_enabled)
            ablation.append(before);binding.append(after)
        visual=VisualEvidence(g);pairs,ur,ut=match_anchors(ra,ta,u,g['alignment_result'],visual)
        pairs=constrain_cross_drawing(pairs,ra,ta,(rm,tm),visual)
        cache=base.get('text_observation_evidence',{}).get('cache_path');ocr=read(cache)['observations'] if cache and Path(cache).exists() else []
        symbols,sa=anchor_changes(reference,target,pairs,ra,ta,u,g['alignment_result'],visual,indices,ocr)
        text,na,domain_rejections,original_native_audit=native_text_changes(reference,target,indices,ocr,g['alignment_result'],visual,u,ra,ta,pairs)
        digits,da=digit_changes(reference,target,[r for r in na if r['observation_domain']=='DIMENSION' and not r['reading_support_rejections']],indices,u,visual)
        digit_entities={p['entity_id'] for p in digits}
        for row in na:
            if row['entity_id'] in digit_entities:row['status']='CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT'
        recovered,shift_audit=recover_shifted_labels(base,indices,ocr,(ra,ta),reference,target,g['alignment_result'],visual,u,text+digits)
        digits+=recovered
        na+=[r for r in shift_audit if r['status']=='CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT']
        raw_text=guard_raw_readings(base,recheck_raw_text(base,visual,na),(ra,ta))
        walls,wa=wall_changes(reference,target,(rm,tm),u,g['alignment_result'],visual,(ra,ta))
        connections,ca=connection_changes(reference,target,pairs,(ra,ta),(rm,tm))
        movements,ma=closed_guard_movements(reference,target,[u.opening,tu.opening],u,g['alignment_result'],visual,rm['unit'] if rm else u.h)
        unmatched=unmatched_observations(reference,target,ra,ta,ur,ut,u,g['alignment_result'],visual)
        proposals=symbols+text+digits+walls+connections+movements+unmatched
        property_audit=reassess(proposals,pairs,(ra,ta),(rm,tm),g['alignment_result'])
        events,semantics,_,assignments=fuse_events(base,proposals,pairs,ra,ta,na,raw_text,g,reference,target,u,visual)
        for e,s in zip(events,semantics):
            if not s.get('facets'):
                s['room_name']=' / '.join(u.names(u.context_for_bbox(e['reference_geometry'][0]['bbox'])))
        audit,masks=raster_audit(g,cfg,proposals)
        payload={**base,'version':RULES['version'],'events':events,'interpretations':semantics,
            'raw_events':deepcopy(base['events']),'raw_interpretations':deepcopy(base['interpretations']),
            'raw_candidate_assignments':assignments,'discovery_proposals':proposals,'correspondences':pairs,
            'original_anchor_observations':original_anchors,'circular_glyph_reassessment':glyph_audit,
            'observation_domain_rejections':domain_rejections,'untyped_native_comparison_audit':original_native_audit,
            'object_property_reassessment':property_audit,
            'shifted_numeric_label_reassessment':shift_audit,
            'observation_bundles':{'reference':[public_anchor(a) for a in ra],'target':[public_anchor(a) for a in ta]},
            'constraint_ledger':binding,'without_contact_constraints':ablation,
            'reference_context_revalidation':ctx,'reference_understanding':u.summary(),
            'reference_object_relations':plain(rm['objects']) if rm else [],
            'target_local_queries':plain(tm['local_queries']) if tm else [],
            'tile_source_recovery_queries':plain(tm.get('local_recovery_queries',[])) if tm else [],
            'target_objects':plain(tm['objects']) if tm else [],
            'wall_correspondences':wa,'raster_filter_audit':audit,
            'connection_reassessment':ca,
            'fusion_reassessment':{'symbols_and_parts':sa,'native_text':na,'numeric_digits':da,'raw_text':raw_text,'movement_hypotheses':ma},
            'constraint_rules':RULES,'prior_rules':PRIOR_RULES,'baseline_replay':replay,
            'contract':{'raw_candidates_preserved':digest(base['events'])==raw_digest,'raw_geometry_preserved':True,
                'target_full_CTX_generated':False,'semantic_display_gates_detection':False,'TBox_used':False,
                'original_research_changed':False,'excluded_candidates_preserved':True},
            'metrics':{**base['metrics'],'raw_legacy_events':len(base['events']),'fused_events':len(events),
                'accepted_anchor_pairs':sum(p['status']=='ACCEPTED_CORRESPONDENCE_CANDIDATE' for p in pairs),
                'reading_disagreements_retained':sum(r['status']=='READING_DISAGREEMENT_RETAINED_NOT_CHANGE_EVENT' for r in raw_text),
                'symbol_change_proposals':len(symbols),'numeric_digit_changes':len(digits),'wall_change_proposals':len(walls),
                'movement_proposals':len(movements),'space_explained_events':sum(bool(s.get('room_name')) for s in semantics),
                'object_explained_events':sum(bool(s.get('facets')) for s in semantics),'elapsed_seconds':time.perf_counter()-started}}
        assert digest(payload['raw_events'])==raw_digest
        payload['reference_understanding']['prior_ctx_asset']=payload['reference_understanding'].get('ctx_source')
        payload['reference_understanding']['ctx_source']='reference_context_revalidation + reference_contexts.npz'
        assert hashlib.sha256(g['added_mask'].tobytes()+g['removed_mask'].tobytes()).hexdigest()==mask_before
        payload=plain(present(payload,reference,target,semantic_enabled,context_model=rm))
        if output_dir:
            save_result(payload,g,reference,target,output_dir)
            np.savez_compressed(Path(output_dir)/'raster_filter_masks.npz',**masks)
            if rm:np.savez_compressed(Path(output_dir)/'reference_contexts.npz',components=rm['components'],grid_origin=rm['grid']['origin_native'],cell_size=rm['grid']['cell_size_native_px'])
        return payload,g
    except Exception as exc:
        import traceback
        base['constraint_failure']={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),'original_candidates_preserved':True}
        payload=present(base,reference,target,semantic_enabled)
        if output_dir and not Path(output_dir).exists():save_result(payload,g,reference,target,output_dir)
        return payload,g
