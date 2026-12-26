"""Reuse global assignment while removing unsupported union-of-alternatives votes."""
from floorplan_change.constraint_fusion.constraints import assign_objects as previous_assignment


def assign_objects(anchors,u,index,model,*,enabled=True):
    withheld=[]
    for anchor in anchors:
        parts=anchor['parts']
        ambiguous=(len(anchor['composition_candidates'])>1 or len(anchor.get('spans',[]))>1 or
            any(p.get('resolution')!='EXACT_PRIMITIVE' for p in parts))
        if parts and ambiguous:
            withheld.append((anchor,parts))
            anchor['parts']=[]
    ledger,anchors=previous_assignment(anchors,u,index,model,enabled=enabled)
    ledger['ambiguous_source_union_not_used_as_positive_vote']=[{
        'symbol_id':anchor['anchor_id'],'source_ids':[p['source_id'] for p in parts],
        'reason':'UNION_OF_COMPETING_COMPOSITIONS_OR_PRIMITIVE_EDGE_ALIASES_NOT_AN_OBJECT',
        'original_parts_preserved':True} for anchor,parts in withheld]
    if not enabled:
        for anchor,parts in withheld:anchor['parts']=parts
    return ledger,anchors
