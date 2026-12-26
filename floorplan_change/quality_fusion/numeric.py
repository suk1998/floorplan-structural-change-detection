"""Re-evaluate saved OCR pairs whose printed dimension label shifted locally."""
import numpy as np
from shapely.geometry import box
from floorplan_change.cooperative.common import canonical,uid,project_bbox,center,union_bounds
from floorplan_change.cooperative.discovery import proposal,word_overlap
from floorplan_change.constraint_fusion.changes import numeric_digits
from .observations import domain
from .rules import RULES


def recover_shifted_labels(base,indices,ocr,anchors,reference,target,alignment,visual,u,known):
    semantics={s['event_id']:s for s in base['interpretations']}
    existing={p['entity_id'] for p in known};out=[];audit=[]
    for event in base['events']:
        if event['change_type']!='TEXT_READING_DIFFERENCE':continue
        s=semantics[event['event_id']];before,after=s.get('before_value'),s.get('after_value')
        rd,td=numeric_digits(before),numeric_digits(after)
        if not rd or not td or rd==td:continue
        rb=event['reference_geometry'][0]['bbox'];tb=event['target_geometry'][0]['bbox']
        reasons=[]
        if any(domain(v,b,a)['kind']!='DIMENSION' for v,b,a in zip((before,after),(rb,tb),anchors)):
            reasons.append('NOT_TWO_DIMENSION_OBSERVATIONS')
        if len(rd)!=len(td):reasons.append('DIGIT_COUNT_CHANGED_OR_INCOMPLETE')
        if rd==td[::-1]:reasons.append('REVERSED_DIGIT_SEQUENCE_ORIENTATION_AMBIGUITY')
        sources=[w for w in indices[0].text['words'] if canonical(w['text'])==canonical(before) and
            box(*rb).intersection(box(*w['bbox_native'])).area/max(box(*w['bbox_native']).area,1e-8)>=.85]
        if len(sources)!=1:reasons.append('NO_UNIQUE_COMPLETE_ORIGINAL_WORD')
        target_obs=[o for o in ocr if o['frame_role']=='TARGET' and word_overlap(tb,o['native_bbox_xyxy_edge'])>=.45]
        alternatives={canonical(o['raw_text']) for o in target_obs}
        if alternatives!={canonical(after)}:reasons.append('TARGET_READING_CONFLICT_OR_ABSENCE')
        if max([o.get('engine_score',0.) for o in target_obs] or [0.])<RULES['ocr_min_reading_score']:
            reasons.append('LOW_TARGET_READING_SCORE')
        native_conflicts=[w for w in indices[1].text['words'] if word_overlap(tb,w['bbox_native'])>=.45 and
            canonical(w['text'])!=canonical(after)]
        if native_conflicts:reasons.append('TARGET_NATIVE_TEXT_CONFLICT')
        projected=project_bbox(rb,alignment.reference_to_target.matrix)
        delta=np.abs(center(tb)-center(projected));height=max(rb[3]-rb[1],tb[3]-tb[1]);width=max(rb[2]-rb[0],tb[2]-tb[0])
        if min(delta)>min(height,width)*.5 or max(delta)>max(height,width):reasons.append('NOT_LOCAL_SAME_BASELINE_LABEL_PAIR')
        shape=visual.inspect(union_bounds([projected,tb]))
        if not shape['geometry_supports_change']:reasons.append('NO_LOCAL_GLYPH_CHANGE_SUPPORT')
        entity=uid('native-word',[reference.frame_id,sources[0]['observation_id']]) if len(sources)==1 else None
        if entity in existing:reasons.append('ALREADY_COMPARED_NATIVE_WORD')
        row=dict(raw_event_id=event['event_id'],entity_id=entity,native_before=before,chosen_after=after,
            reference_bbox=rb,target_bbox=tb,reason_codes=reasons,local_shape_recheck=shape,
            observation_domain='DIMENSION',type_compatible=True,source_native_words=sources,
            source_ocr_ids=[o['observation_id'] for o in target_obs],same_model_views_not_independent_votes=True,
            status='SHIFTED_COMPLETE_LABEL_SUPPORTED' if not reasons else 'PRESERVED_UNRESOLVED_OR_ALREADY_COMPARED')
        audit.append(row)
        if reasons:continue
        row['status']='CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT'
        cids=u.context_for_bbox(rb)
        out.append(proposal(entity,['DIMENSION_DIGITS_CHANGED'],reference,target,rb,tb,event['source_evidence_ids']+
            [reference.frame_id+':'+sources[0]['observation_id']],kind='NATIVE_TEXT_ANCHOR',before_value=before,after_value=after,
            space_names=u.names(cids),reference_context_ids=cids,identity_level='COMPLETE_SOURCE_WORD_WITH_REVALIDATED_LOCAL_OCR_PAIR',
            original_reassessment=row,observation_domain='DIMENSION',object_composition_types=[],source_anchor_ids=[],symbol_bboxes=None))
        existing.add(entity)
    return out,audit
