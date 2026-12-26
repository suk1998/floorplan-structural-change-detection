"""Measure paired finite source intervals instead of an event envelope."""
import numpy as np
from floorplan_change.cooperative.common import transform
from .rules import RULES


def interval_properties(reference_span,target_span,matrix):
    r=transform(reference_span,matrix);t=np.asarray(target_span,float)
    rl=float(np.linalg.norm(r[1]-r[0]));tl=float(np.linalg.norm(t[1]-t[0]))
    if min(rl,tl)<1e-8:return {'status':'DEGENERATE_SOURCE_INTERVAL'}
    rd=(r[1]-r[0])/rl;td=(t[1]-t[0])/tl
    sine=abs(float(rd[0]*td[1]-rd[1]*td[0]));normal=np.array([-rd[1],rd[0]])
    delta=t.mean(axis=0)-r.mean(axis=0);tolerance=RULES['property_tolerance_native_px']
    attrs=[]
    if sine>.1:attrs.append('SOURCE_INTERVAL_ORIENTATION_CHANGED')
    if abs(tl-rl)>tolerance:attrs.append('SOURCE_INTERVAL_LENGTH_CHANGED')
    if np.linalg.norm(delta)>tolerance:attrs.append('SOURCE_INTERVAL_POSITION_CHANGED')
    return {'status':'INTERVAL_PROPERTIES_CHANGED' if attrs else 'SOURCE_INTERVAL_PROPERTIES_STABLE',
        'change_types':attrs,'reference_in_target':r.tolist(),'target_interval':t.tolist(),
        'length_before_native_px':rl,'length_after_native_px':tl,'delta_length_native_px':tl-rl,
        'delta_center_native_px':delta.tolist(),'normal_displacement_native_px':abs(float(delta@normal)),
        'orientation_sine':sine,'event_envelope_used_as_object_extent':False}


def reassess(proposals,pairs,anchors,models,alignment):
    objects=[{o['object_id']:o for o in (m['objects'] if m else [])} for m in models]
    indices=[{a['anchor_id']:a for a in rows} for rows in anchors];ledger=[]
    for pair in pairs:
        if pair['status']!='ACCEPTED_CORRESPONDENCE_CANDIDATE':continue
        aa=[index[pair[key]] for index,key in zip(indices,('reference_anchor_id','target_anchor_id'))]
        if aa[0]['kind']!='CIRCULAR_CODE':continue
        oo=[index.get(a.get('constraint_binding',{}).get('object_id')) for index,a in zip(objects,aa)]
        row={'pair_id':pair['pair_id'],'reference_object_id':oo[0]['object_id'] if oo[0] else None,
            'target_object_id':oo[1]['object_id'] if oo[1] else None,'status':'OBJECT_COMPOSITION_UNRESOLVED',
            'physical_property_change_supported':False,'symbol_location_is_object_location':False}
        if all(oo):
            row['source_ids']=[o['source_ids']+o.get('arc_source_ids',[])+o.get('leaf_source_ids',[]) for o in oo]
            # Parallel bundles with uncertain finite extent/role cannot prove
            # a physical window resize by their bounding box alone.
            supported=all(o.get('span_native') and o['source_ids'] and
                'UNRESOLVED' not in o['kind'] and not o.get('excluded_reasons') for o in oo)
            if oo[0]['role']!=oo[1]['role']:
                row['status']='CONFLICTING_OBJECT_ROLES'
            elif supported:
                row.update(interval_properties(oo[0]['span_native'],oo[1]['span_native'],alignment.reference_to_target.matrix))
                # A radial span can be the open leaf rather than the wall gap.
                # Its rotation must not become a claimed doorway movement.
                extent_verified=all(o['kind'] in ('FACING_CAPS','PARALLEL_FRAME') for o in oo)
                row['finite_boundary_extent_verified']=extent_verified
                row['physical_property_change_supported']=extent_verified and bool(row.get('change_types'))
                row['property_claim_level']='SOURCE_SUPPORTED_CANDIDATE' if extent_verified else 'RADIAL_SPAN_ALTERNATIVE_NOT_VERIFIED_WALL_GAP'
            else:row['status']='FINITE_OBJECT_EXTENT_UNRESOLVED'
        ledger.append(row)
        for p in proposals:
            if p['entity_id']!=pair['pair_id']:continue
            p['object_property_recheck']=row
            p['glyph_reading_supported']=all(a.get('glyph_reading_supported',False) for a in aa)
            p['glyph_rechecks']=[a.get('glyph_recheck') for a in aa]
            rc,tc=[str(a['reading']).split('/') for a in aa]
            changed=[kind for i,kind in enumerate(('TYPE','NUMBER'))
                if len(rc)==len(tc)==2 and rc[i]!=tc[i]]
            p['glyph_changed_components']=changed
            p['glyph_change_supported']=bool(changed) and all(
                a.get('glyph_recheck',{}).get('components',{}).get(kind,{}).get('supported',False)
                for kind in changed for a in aa)
    return ledger
