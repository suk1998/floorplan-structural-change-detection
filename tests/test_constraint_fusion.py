import unittest
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString

from floorplan_change.constraint_fusion.changes import numeric_digits,digit_changes
from floorplan_change.constraint_fusion.constraints import assign_objects
from floorplan_change.constraint_fusion.spaces import wall_sections,side_query,ReliableUnderstanding
from floorplan_change.constraint_fusion.presentation import present,export_csv,COLUMNS


class ConstraintFusionTests(unittest.TestCase):
    def test_digits_are_compared_without_claiming_decimal_thousands_equivalence(self):
        self.assertEqual(numeric_digits('6,470'),'6470')
        self.assertEqual(numeric_digits('6.570'),'6570')
        self.assertIsNone(numeric_digits('6.O70'))
        self.assertNotEqual(numeric_digits('6,470'),numeric_digits('6.570'))

    def test_wall_sections_require_both_original_faces_and_split_at_junctions(self):
        records=[{'source_id':str(i),'points_native':points} for i,points in enumerate(([[0,0],[100,0]],[[0,10],[100,10]],[[50,-10],[50,20]]))]
        pair=dict(candidate_id='pair',boundaries=[[[0,0],[100,0]],[[0,10],[100,10]]],polygon=[[0,0],[100,0],[100,10],[0,10]])
        walls,rejected=wall_sections({'records':records,'pairs':[pair]},10.)
        self.assertEqual(len(walls),2)
        self.assertTrue(all(w['face_coverage']==[1.,1.] for w in walls))
        walls,rejected=wall_sections({'records':records[:1],'pairs':[pair]},10.)
        self.assertFalse(walls);self.assertTrue(rejected)

    def test_direct_side_query_preserves_both_sides(self):
        mask=np.ones((20,30),int);mask[11:]=2
        model=dict(grid=dict(origin_native=[0,0],cell_size_native_px=1),components=mask,
            contexts={1:{'space_name_candidates':['A','B']},2:{'space_name_candidates':['C']}})
        sides=side_query(model,[[4,10],[24,10]],3.)
        self.assertEqual([s['context_id'] for s in sides],[1,2])
        self.assertEqual(sides[0]['space_names'],['A','B'])

    def test_leaked_context_names_are_not_hard_evidence(self):
        u=object.__new__(ReliableUnderstanding)
        u.contexts={1:{'space_name_candidates':['X']},2:{'space_name_candidates':['Y','Z']}}
        u._invalid_context_ids={1}
        self.assertEqual(u.names([1,2]),['Y','Z'])

    def test_side_query_cannot_jump_across_observed_material(self):
        components=np.ones((20,30),int);components[11:]=2
        usable=np.ones_like(components,bool);usable[11]=False
        model=dict(grid=dict(origin_native=[0,0],cell_size_native_px=1),components=components,
            contexts={1:{'space_name_candidates':['A']},2:{'space_name_candidates':['B']}},masks={'usable':usable})
        sides=side_query(model,[[4,10],[24,10]],3.)
        self.assertEqual(sides[1]['context_id'],0)

    def test_clearance_margin_is_not_treated_as_original_wall_material(self):
        components=np.ones((20,30),int);components[11:]=2
        usable=np.ones_like(components,bool);usable[11]=False
        model=dict(grid=dict(origin_native=[0,0],cell_size_native_px=1),components=components,
            contexts={1:{'space_name_candidates':['A']},2:{'space_name_candidates':['B']}},
            masks={'usable':usable,'raw_free':np.ones_like(usable)})
        self.assertEqual(side_query(model,[[4,10],[24,10]],3.)[1]['context_id'],2)

    def test_global_assignment_allows_unmatched_and_retains_exclusions(self):
        a={'anchor_id':'s','kind':'CIRCULAR_CODE','center':[0,0],'radius':1,'parts':[], 'composition_candidates':[]}
        obj=dict(object_id='o',source_ids=[],role='WINDOW_CANDIDATE',_shape=LineString([[5,0],[5,1]]),context_ids=[],code_candidates=[])
        model=dict(objects=[obj],unit=1.,walls=[],grid={'cell_size_native_px':1})
        u=SimpleNamespace(h=1.,names=lambda ids:[],_build_relations=lambda:None)
        index=SimpleNamespace(native_shapes={})
        ledger,_=assign_objects([a],u,index,model)
        self.assertIsNone(ledger['bindings'][0]['object_id'])
        self.assertTrue(ledger['candidates']);self.assertTrue(ledger['converged'])

    def test_two_symbols_competing_for_one_object_remain_ambiguous(self):
        anchors=[dict(anchor_id=s,kind='CIRCULAR_CODE',center=[0,0],radius=10.,parts=[],composition_candidates=[]) for s in ('a','b')]
        obj=dict(object_id='o',source_ids=[],role='WINDOW_CANDIDATE',_shape=LineString([[1,0],[1,2]]),context_ids=[],code_candidates=[])
        ledger,_=assign_objects(anchors,SimpleNamespace(h=1.,_build_relations=lambda:None),SimpleNamespace(),
            dict(objects=[obj],unit=10.,walls=[],grid={'cell_size_native_px':1}),enabled=False)
        self.assertTrue(all(b['object_id'] is None for b in ledger['bindings']))

    def test_customer_csv_has_exactly_six_columns_and_keeps_review_rows(self):
        import csv,io
        rows=[dict(zip(COLUMNS,[1,'A','기하 요소','형상','추가','검토 필요']))]
        parsed=list(csv.DictReader(io.StringIO(export_csv(rows).decode('utf-8-sig'))))
        self.assertEqual(list(parsed[0]),COLUMNS);self.assertEqual(parsed[0]['번호'],'1')


if __name__=='__main__':unittest.main()
