"""Typed use of the existing Native/OCR comparison; rejected observations survive."""
from copy import copy
from shapely.geometry import box

from floorplan_change.cooperative.discovery import native_text_changes as previous_compare
from floorplan_change.cooperative.common import canonical
from floorplan_change.constraint_fusion.changes import numeric_digits
from .observations import domain,compatible
from .rules import RULES


def native_text_changes(reference,target,indices,ocr,alignment,visual,u,ra,ta,pairs):
    _,original=previous_compare(reference,target,indices,ocr,alignment,visual,u,ra,ta,pairs)
    classified={o['observation_id']:domain(o['raw_text'],o['native_bbox_xyxy_edge'],
        ra if o['frame_role']=='REFERENCE' else ta) for o in ocr}
    by_id={o['observation_id']:o for o in ocr}
    proposals=[];audits=[]
    for kind in ('SPACE_NAME','CIRCULAR_CODE','DIMENSION','GENERAL_TEXT'):
        idx=copy(indices[0]);idx.text={**idx.text,'words':[w for w in idx.text['words']
            if domain(w['text'],w['bbox_native'],ra)['kind']==kind]}
        subset=[o for o in ocr if classified[o['observation_id']]['kind']==kind]
        ps,rows=previous_compare(reference,target,(idx,indices[1]),subset,alignment,visual,u,ra,ta,pairs)
        for row in rows:
            row['observation_domain']=kind
            row['type_compatible']=True
            row['target_engine_score']=by_id[row['chosen_ocr_observation_id']].get('engine_score',0.)
            reasons=[]
            if row['target_engine_score']<RULES['ocr_min_reading_score']:reasons.append('LOW_TARGET_READING_SCORE')
            rd,td=numeric_digits(row['native_before']),numeric_digits(row['chosen_after'])
            if rd and td and rd!=td and rd==td[::-1]:reasons.append('REVERSED_DIGIT_SEQUENCE_ORIENTATION_AMBIGUITY')
            if rd and td and len(rd)!=len(td):reasons.append('DIGIT_COUNT_CHANGED_OR_INCOMPLETE')
            row['reading_support_rejections']=reasons
            if reasons and row['status']=='CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT':row['status']='READING_CONFIDENCE_OR_COMPLETENESS_UNRESOLVED'
        by_entity={row['entity_id']:row for row in rows}
        for p in ps:
            p['observation_domain']=kind
            row=by_entity[p['entity_id']];tb=box(*row['target_bbox'])
            p['native_target_reading_supported']=any(canonical(w['text'])==canonical(row['chosen_after']) and
                tb.intersection(box(*w['bbox_native'])).area/max(box(*w['bbox_native']).area,1e-8)>=.85 for w in indices[1].text['words'])
        # Circular symbol fragments belong to the whole symbol comparison, not
        # a second Native-word interpretation of its upper/lower component.
        proposals.extend(p for p in ps if kind not in ('CIRCULAR_CODE','DIMENSION') and not by_entity[p['entity_id']]['reading_support_rejections'])
        audits.extend(rows)
    typed={r['entity_id']:r for r in audits};ledger=[]
    for row in original:
        r=domain(row['native_before'],row['reference_bbox'],ra)
        t=domain(row['chosen_after'],row['target_bbox'],ta)
        row['reference_domain']=r;row['target_domain']=t
        if not compatible(r,t):
            ledger.append({**row,'status':'CROSS_DOMAIN_CORRESPONDENCE_REJECTED',
                'original_status':row['status'],'reason_codes':['DIFFERENT_OBSERVATION_TYPES'],
                'replacement_entity_id':row['entity_id'] if row['entity_id'] in typed else None,
                'source_candidate_preserved':True})
    return proposals,audits,ledger,original


def guard_raw_readings(base,checks,anchors):
    interpretations={r['event_id']:r for r in base['interpretations']}
    events={r['event_id']:r for r in base['events']}
    for check in checks:
        e=events[check['raw_event_id']];s=interpretations[e['event_id']]
        r=domain(s.get('before_value'),e['reference_geometry'][0]['bbox'],anchors[0])
        t=domain(s.get('after_value'),e['target_geometry'][0]['bbox'],anchors[1])
        check['observation_domains']=[r,t]
        if not compatible(r,t):
            check['status']='READING_DISAGREEMENT_RETAINED_NOT_CHANGE_EVENT'
            check['reason_codes'].append('DIFFERENT_OBSERVATION_TYPES')
    return checks
