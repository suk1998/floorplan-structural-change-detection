"""Executable one-way annotation boundary: semantic failure never gates geometry events."""
from copy import deepcopy


def annotate_geometry_events(geometric_events,semantic_interpreter=None):
    """Preserve every geometric record and return semantic annotations separately.

    This adapter does not run a detector or change event type, geometry, confidence,
    identity or source provenance. The interpreter receives a private event copy.
    """
    retained=deepcopy(geometric_events);annotations=[]
    for index,event in enumerate(retained):
        event_id=event.get('event_id',f'event-index:{index}')
        if semantic_interpreter is None:interpretation={'status':'SEMANTIC_UNAVAILABLE'}
        else:
            try:
                value=semantic_interpreter(deepcopy(event))
                interpretation=value if isinstance(value,dict) else {'status':'SEMANTIC_UNAVAILABLE','reason':'INVALID_INTERPRETER_RESULT'}
            except Exception as exc:interpretation={'status':'SEMANTIC_INTERPRETATION_FAILED','error_type':type(exc).__name__}
        annotations.append({'geometric_event_id':event_id,'interpretation':interpretation})
    return {'geometric_events':retained,'semantic_annotations':annotations,
        'contract':{'semantic_result_is_detection_gate':False,'geometric_records_suppressed':0,'geometric_records_rewritten':0}}
