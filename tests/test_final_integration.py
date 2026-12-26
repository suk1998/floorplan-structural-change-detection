"""Cross-channel safety contracts for the final integration."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, box

from floorplan_change.integrated.assets import Understanding
from floorplan_change.integrated.engine import digest, symbol_hits
from research_tools.object_relation_semantics.geometry_contract import annotate_geometry_events


def test_semantic_interpreter_mutation_and_failure_cannot_erase_geometry():
    events = [{'event_id':'x','bbox':[1,2,3,4], 'evidence':['native:42']}]
    before = digest(events)
    def broken(private):
        private.clear()
        raise RuntimeError('unavailable semantic asset')
    result = annotate_geometry_events(events, broken)
    assert digest(result['geometric_events']) == before == digest(events)
    assert result['semantic_annotations'][0]['interpretation']['status'] == 'SEMANTIC_INTERPRETATION_FAILED'


def test_direct_and_indirect_context_relations_do_not_invent_names():
    u = Understanding.__new__(Understanding)
    u.contexts = {1:{'space_name_candidates':['A','open'], 'space_observation_ids':['a','open']},
                  2:{'space_name_candidates':['B'], 'space_observation_ids':['b']},
                  3:{'space_name_candidates':['C'], 'space_observation_ids':['c']}}
    u.objects = [{'role':'DOOR_CANDIDATE','two_sided':True,'object_id':str(i),'context_ids':p,'code_candidates':[]}
                 for i,p in enumerate(([1,2],[2,3]))]
    u.direct, u.groups = [], []
    u._build_relations()
    assert u.relation_between('A','B')[0]['kind'] == 'DIRECT'
    assert u.relation_between('A','C')[0]['kind'] == 'INDIRECT'
    assert u.relation_between('A','open')[0]['kind'] == 'CONTINUOUS_MULTIPLE_NAME_CTX'
    assert u.relation_between('missing','C') == []
    assert not any(g['physical_group_function_confirmed'] for g in u.groups)


def test_symbol_observations_require_actual_target_overlap():
    symbol = {'observation_id':'t:1','kind':'SPACE_NAME','candidate':'new','status':'REVIEW_CANDIDATE',
              'review_candidate':True,'geometry':{'native':{'bbox':[10,10,20,20]}}}
    assert symbol_hits({'observations':[symbol]}, [0,0,5,5]) == []
    assert symbol_hits({'observations':[symbol]}, [12,12,15,15])[0]['reading'] == 'new'
    assert symbol_hits(None, [12,12,15,15]) == []


def load_tests(loader, standard_tests, pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name,value in globals().items()
                              if name.startswith('test_') and callable(value))
