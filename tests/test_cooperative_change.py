"""Behavioral contracts for content-blind correspondence and source preservation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from shapely.geometry import LineString

from floorplan_change import Config,run_pipeline
from floorplan_change.ui.pdf_loader import load_frame_bytes
from floorplan_change.ui.event_view import raster_customer_events
from floorplan_change.integrated.engine import digest
from floorplan_change.cooperative.common import VisualEvidence,canonical
from floorplan_change.cooperative.correspondence import match_anchors
from floorplan_change.cooperative.discovery import native_identifier_check,closed_guard_movements,proposal
from floorplan_change.cooperative.events import fuse_events
from floorplan_change.cooperative.engine import compare


def frame_pair():
    a=np.full((160,200,3),255,np.uint8);b=a.copy()
    cv2.rectangle(a,(20,30),(65,55),(0,0,0),3);cv2.rectangle(b,(40,30),(85,55),(0,0,0),3)
    data=[cv2.imencode('.png',im)[1].tobytes() for im in (a,b)]
    return [load_frame_bytes(v,'test.png',role) for v,role in zip(data,('REFERENCE','TARGET'))]


def anchor(aid,reading,point):
    x,y=point
    return {'anchor_id':aid,'kind':'CIRCULAR_CODE','reading':reading,'bbox':[x-10,y-10,x+10,y+10],
        'center':[x,y],'radius':10.,'_shape':LineString([(x,y),(x+3,y)]),'object_source_bbox':[x,y,x+3,y],
        'spans':[],'composition_types':['RADIAL_ARC_LEAF'],'reference_context_ids':[1],'parts':[{}]}


class FusionContracts(unittest.TestCase):
    def test_identity_does_not_use_matching_code_content(self):
        ra=[anchor('r','old',[30,30])]
        ta=[anchor('changed','new',[30,30]),anchor('same-code-wrong-location','old',[60,30])]
        u=SimpleNamespace(h=15,lookup=lambda point:1)
        alignment=SimpleNamespace(reference_to_target=SimpleNamespace(matrix=np.eye(3)),target_to_reference=SimpleNamespace(matrix=np.eye(3)))
        visual=SimpleNamespace(mask=lambda b:None,surrounding_similarity=lambda b,e:1.)
        pairs,_,_=match_anchors(ra,ta,u,alignment,visual)
        self.assertEqual(pairs[0]['target_anchor_id'],'changed')
        self.assertEqual(pairs[0]['status'],'ACCEPTED_CORRESPONDENCE_CANDIDATE')
        self.assertFalse(pairs[0]['evidence']['content_used_for_identity'])

    def test_native_symbol_conflict_is_kept(self):
        a=anchor('x','Q/9',[30,30])
        index=SimpleNamespace(frame=SimpleNamespace(frame_id='ref'),text={'words':[
            {'observation_id':'word:1','text':'7','bbox_native':[28,23,32,27]}]})
        check=native_identifier_check(a,index)
        self.assertTrue(check['conflict']);self.assertEqual(check['values'],['7'])

    def test_valid_thousands_separator_is_not_decimal_guess(self):
        self.assertEqual(canonical(' 1,234 '),'1234')
        self.assertNotEqual(canonical('1.234'),canonical('1,234'))

    def test_wrong_source_failure_keeps_actual_geometric_candidates(self):
        r,t=frame_pair();g=run_pipeline(r,t,config=Config(registration=False,roi=(0,0,1,1)))
        events,interpretations=raster_customer_events(g,r,t)
        baseline={'events':events,'interpretations':interpretations,'changes':g['changes'],'metrics':{},'rows':[]}
        with tempfile.TemporaryDirectory() as directory:
            wrong=Path(directory)/'wrong.pdf';wrong.write_bytes(b'wrong source')
            with patch('floorplan_change.cooperative.engine.load_baseline',return_value=(deepcopy(baseline),g,{})):
                p,_=compare(r,t,[wrong,wrong])
        self.assertEqual(digest(p['events']),digest(events))
        self.assertEqual(digest(p['changes']),digest(g['changes']))
        self.assertTrue(p['cooperative_failure']['raw_candidates_retained'])

    def test_two_raw_regions_of_one_entity_get_one_representative(self):
        r,t=frame_pair();g=run_pipeline(r,t,config=Config(registration=False,roi=(0,0,1,1)))
        visual=VisualEvidence(g)
        events,interpretations=raster_customer_events(g,r,t)
        # The single source-backed text/profile entity covers all changed ink.
        p=proposal('entity',['NATIVE_OCR_TEXT_CHANGED'],r,t,[0,0,100,100],[0,0,100,100],['part'],kind='NATIVE_TEXT_ANCHOR',
            before_value='a',after_value='b',space_names=[],reference_context_ids=[],identity_level='TEST_SOURCE_ENTITY',
            original_reassessment={'entity_id':'entity'},object_composition_types=[],source_anchor_ids=[],symbol_bboxes=None)
        base={'events':events,'interpretations':interpretations}
        fused,_,_,assignments=fuse_events(base,[p],[],[],[],[],[],g,r,t,SimpleNamespace(),visual)
        self.assertEqual(len(fused),1)
        self.assertEqual(set(fused[0]['raw_member_event_ids']),{e['event_id'] for e in events})
        self.assertTrue(all(a['representative_event_id']==fused[0]['event_id'] for a in assignments))
        self.assertEqual(digest(base['events']),digest(events))

    def test_move_requires_add_and_remove_and_mutual_unique_target(self):
        r,t=frame_pair()
        def guard(key,x):return {'guard_id':key,'outline_native':[[x,30],[x+10,30],[x+10,50],[x,50],[x,30]],'source_ids':[key]}
        alignment=SimpleNamespace(reference_to_target=SimpleNamespace(matrix=np.eye(3)),target_to_reference=SimpleNamespace(matrix=np.eye(3)))
        u=SimpleNamespace(lookup=lambda p:1,names=lambda ids:['observed context'])
        class Visual:
            def __init__(self,removed):self.removed=removed
            def inspect(self,b):return {'channels':{'T2_A':{'added':30,'removed':self.removed},'T2_C':{'added':30,'removed':self.removed},'T2_B':{}}}
        before={'closed_outline_query_guards':[guard('r1',20)]};after={'closed_outline_query_guards':[guard('t',45)]}
        moves,_=closed_guard_movements(r,t,[before,after],u,alignment,Visual(0),10)
        self.assertEqual(moves,[])
        moves,_=closed_guard_movements(r,t,[before,after],u,alignment,Visual(30),10)
        self.assertEqual(len(moves),1)
        before['closed_outline_query_guards'].append(guard('r2',70))
        moves,audit=closed_guard_movements(r,t,[before,after],u,alignment,Visual(30),10)
        self.assertEqual(moves,[])
        self.assertTrue(all(a['status']=='MOVEMENT_AMBIGUOUS_TARGET_REUSED' for a in audit))


if __name__=='__main__':unittest.main()
