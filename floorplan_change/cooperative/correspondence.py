"""Content-blind, evidence-ranked correspondence; competing alternatives retained."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .common import RULES,center,project_bbox,transform,union_bounds,uid
from .observations import target_context_query


def match_anchors(reference,target,u,alignment,visual):
    matrix=alignment.reference_to_target.matrix;inverse=alignment.target_to_reference.matrix
    circles=[a['radius'] for a in reference if a.get('radius')]
    unit=float(np.median(circles)) if circles else u.h
    cost=np.full((len(reference),len(target)),1e6)
    evidence={}
    target_contexts={a['anchor_id']:target_context_query(a,u,inverse,target) for a in target}
    for i,r in enumerate(reference):
        projected=transform([r['center']],matrix)[0]
        rb=project_bbox(r['bbox'],matrix)
        for j,t in enumerate(target):
            if r['kind']!=t['kind']:continue
            scale=max(r.get('radius') or unit,t.get('radius') or unit)
            distance=float(np.linalg.norm(projected-t['center']))
            if distance>RULES['anchor_search_radii']*scale:continue
            if r.get('radius') and t.get('radius') and max(r['radius'],t['radius'])/min(r['radius'],t['radius'])>RULES['anchor_radius_ratio_max']:continue
            envelope=union_bounds([rb,t['bbox']]);pad=scale*2
            envelope=[envelope[0]-pad,envelope[1]-pad,envelope[2]+pad,envelope[3]+pad]
            exclude=visual.mask(union_bounds([rb,t['bbox']]))
            similarity=visual.surrounding_similarity(envelope,exclude)
            rt,tt=set(r['composition_types']),set(t['composition_types'])
            comp=len(rt&tt)/len(rt|tt) if rt|tt else None
            rc,tc=set(r['reference_context_ids']),set(target_contexts[t['anchor_id']]['context_ids'])
            ctx=len(rc&tc)/len(rc|tc) if rc|tc else None
            values={'position':distance/(RULES['anchor_search_radii']*scale),
                    'surrounding_geometry':1-similarity if similarity is not None else None,
                    'composition':1-comp if comp is not None else None,'space_context':1-ctx if ctx is not None else None}
            weights=RULES['weights'];den=sum(weights[k] for k,v in values.items() if v is not None)
            total=sum(weights[k]*v for k,v in values.items() if v is not None)/den
            cost[i,j]=total
            evidence[i,j]={'distance_native_px':distance,'normalized_feature_costs':values,'weighted_cost':total,
                'surrounding_ink_similarity':similarity,'target_context_query':target_contexts[t['anchor_id']],
                'reference_ctx_ids':r['reference_context_ids'],'content_used_for_identity':False,
                'scope_bbox':envelope,'same_source_derivative_vote_count':0}
    pairs=[];accepted_r=set();accepted_t=set()
    if not len(reference) or not len(target):return [],[],[]
    rr,tt=linear_sum_assignment(cost)
    for i,j in zip(map(int,rr),map(int,tt)):
        if (i,j) not in evidence:continue
        row=sorted(float(v) for k,v in enumerate(cost[i]) if k!=j and v<1e5)
        col=sorted(float(v) for k,v in enumerate(cost[:,j]) if k!=i and v<1e5)
        other=min((row+col) or [1e6]);margin=other-cost[i,j]
        accepted=cost[i,j]<=RULES['anchor_accept_cost'] and margin>=RULES['anchor_uniqueness_margin']
        ev=evidence[i,j]
        # A close circle position alone identifies a symbol anchor. Object-level
        # attribution additionally records existing source composition support.
        level='OBJECT_COMPOSITION_SUPPORTED' if reference[i]['parts'] and target[j]['parts'] else 'SYMBOL_ANCHOR_ONLY'
        pairs.append({'pair_id':uid('pair',[reference[i]['anchor_id'],target[j]['anchor_id']]),
            'reference_anchor_id':reference[i]['anchor_id'],'target_anchor_id':target[j]['anchor_id'],
            'status':'ACCEPTED_CORRESPONDENCE_CANDIDATE' if accepted else 'AMBIGUOUS_CORRESPONDENCE_RETAINED',
            'identity_level':level,'uniqueness_margin':float(margin),'evidence':ev,
            'alternatives':[{'target_anchor_id':target[k]['anchor_id'],'cost':float(cost[i,k])} for k in range(len(target)) if k!=j and cost[i,k]<1e5],
            'physical_identity_confirmed':False})
        if accepted:accepted_r.add(i);accepted_t.add(j)
    return pairs,[a['anchor_id'] for i,a in enumerate(reference) if i not in accepted_r], [a['anchor_id'] for j,a in enumerate(target) if j not in accepted_t]
