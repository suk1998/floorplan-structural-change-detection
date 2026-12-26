import csv,io,unittest
from unittest.mock import patch
from copy import deepcopy
from types import SimpleNamespace
import numpy as np

from floorplan_change.integrated.engine import digest
from floorplan_change.quality_fusion.contextual import direction,relative_position,movement_phrase
from floorplan_change.quality_fusion.presentation import present,export_csv,COLUMNS


def fixture():
    contexts=[dict(context_id='CTX001',space_name_candidates=['거실','주방/식당'],usable_for_hard_constraint=True),
        dict(context_id='CTX002',space_name_candidates=['침실'],usable_for_hard_constraint=True)]
    components=np.ones((50,100),np.int32);components[:,50:]=2
    model=dict(components=components,grid=dict(origin_native=[0.,0.],cell_size_native_px=1.))
    obj=dict(object_id='door',role='DOOR_CANDIDATE',span_native=[[50.,10.],[50.,30.]],source_ids=['original'],
        relation='DIRECT_APERTURE_CONNECTION',sides=[dict(context_id=1),dict(context_id=2)])
    anchor=dict(anchor_id='ref',kind='CIRCULAR_CODE',center=[50.,20.],radius=5.,constraint_binding={'object_id':'door'})
    geometry=dict(bbox=[45.,15.,55.,25.],status='OBSERVED')
    p=dict(kind='PAIRED_SYMBOL_OBJECT',change_types=['COMPOSED_LOCAL_GEOMETRY_CHANGED'],source_anchor_ids=['ref','target'],
        reference_context_ids=[1,2],reference_geometry=[geometry],target_geometry=[geometry])
    event=dict(event_id='e',change_type='COMPOSED_LOCAL_GEOMETRY_CHANGED',change_types=['COMPOSED_LOCAL_GEOMETRY_CHANGED'],
        verification_status='REVIEW',reference_geometry=[geometry],target_geometry=[geometry],source_evidence_ids=[],raw_member_event_ids=[])
    semantic=dict(event_id='e',room_name='거실 / 방',before_value='X/1',after_value='X/1',facets=[p])
    payload=dict(events=[event],interpretations=[semantic],reference_context_revalidation=dict(contexts=contexts,wall_sections=[]),
        reference_object_relations=[obj],observation_bundles=dict(reference=[anchor],target=[dict(anchor_id='target',kind='CIRCULAR_CODE',center=[50.,20.])]),
        config=dict(pixel_tolerance=2),alignment=dict(matrix_r2t=np.eye(3).tolist()))
    return payload,model


class ContextualExplanationTests(unittest.TestCase):
    def test_screen_directions_and_position_are_explicit_and_scale_independent(self):
        self.assertEqual(direction([0,-20]),'북')
        self.assertEqual(direction([-4,4]),'남서')
        self.assertIsNone(direction([1,1],2))
        self.assertEqual(relative_position([5,5],[0,0,100,100]),'북서측')
        self.assertEqual(relative_position([500,500],[0,0,1000,1000]),'중앙부')

    def test_partial_interpretation_keeps_direct_reference_sides_and_open_names(self):
        p,m=fixture();before=digest(p['events']);frames=SimpleNamespace(page_index=0)
        result=present(p,frames,frames,context_model=m);s=result['interpretations'][0]
        self.assertIn('거실·주방/식당',s['customer_description_ko']);self.assertIn('침실',s['customer_description_ko'])
        self.assertIn('연결부',s['customer_description_ko']);self.assertIn('문·개방부 구성 후보',s['customer_description_ko'])
        self.assertEqual(s['room_name'],'거실 / 방')
        self.assertEqual(result['rows'][0]['검증 상태'],'해석 미확정')
        self.assertFalse(s['contextual_explanation_evidence']['target_space_membership_inferred_from_reference'])
        # present adds only its pre-existing public category field to events.
        e=deepcopy(result['events']);e[0].pop('public_evidence_class')
        self.assertEqual(digest(e),before)

    def test_bad_context_is_not_used_as_confirmed_other_room(self):
        p,m=fixture();p['reference_context_revalidation']['contexts'][1]['usable_for_hard_constraint']=False
        frames=SimpleNamespace(page_index=0);result=present(p,frames,frames,context_model=m)
        self.assertNotIn('침실',result['rows'][0]['공간']);self.assertNotIn('연결부',result['interpretations'][0]['customer_description_ko'])

    def test_radial_rotation_is_expression_change_possibility_not_door_movement_fact(self):
        p,m=fixture();s=p['interpretations'][0]
        s['facets'][0]['object_property_recheck']=dict(status='INTERVAL_PROPERTIES_CHANGED',reference_in_target=[[0,0],[10,0]],
            target_interval=[[0,0],[0,10]],orientation_sine=1.,delta_center_native_px=[-5.,5.],property_claim_level='RADIAL_SPAN_ALTERNATIVE_NOT_VERIFIED_WALL_GAP')
        text,evidence=movement_phrase(p['events'][0],s,None,np.eye(3),2.,[{},{}])
        self.assertIn('동서 방향에서 남북 방향',text);self.assertIn('가능성',text);self.assertIn('실제 이동 미확정',text)
        self.assertFalse(evidence['actual_object_movement_confirmed'])

    def test_word_bbox_difference_is_not_confirmed_text_or_member_movement(self):
        e=dict();s=dict(facets=[dict(kind='NATIVE_TEXT_ANCHOR',reference_geometry=[dict(bbox=[0,0,10,10],status='OBSERVED')],
            target_geometry=[dict(bbox=[8,0,18,10],status='OBSERVED')])])
        text,evidence=movement_phrase(e,s,None,np.eye(3),2.,[{},{}])
        self.assertIn('동쪽',text);self.assertIn('판독 범위 차이 가능',text);self.assertFalse(evidence['text_anchor_movement_confirmed'])
        s['facets'][0]['target_geometry'][0]['status']='PROJECTED'
        self.assertEqual(movement_phrase(e,s,None,np.eye(3),2.,[{},{}]),(None,None))

    def test_six_column_export_and_semantics_off_do_not_change_detection(self):
        p,m=fixture();frames=SimpleNamespace(page_index=0)
        enabled=present(deepcopy(p),frames,frames,context_model=m)
        disabled=present(deepcopy(p),frames,frames,False,context_model=m)
        self.assertEqual(enabled['events'],disabled['events'])
        rows=list(csv.DictReader(io.StringIO(export_csv(enabled['rows']).decode('utf-8-sig'))))
        self.assertEqual(list(rows[0]),COLUMNS);self.assertEqual(rows[0]['번호'],'1')
        self.assertIn('Reference 기준',rows[0]['변경 내용']);self.assertIn('연결부',rows[0]['변경 내용'])
        self.assertNotIn('contextual_explanations',disabled)

    def test_description_failure_keeps_events_raw_and_all_generic_rows(self):
        p,m=fixture();frames=SimpleNamespace(page_index=0)
        expected=present(deepcopy(p),frames,frames,False)
        with patch('floorplan_change.quality_fusion.contextual.apply',side_effect=ValueError('incomplete context metadata')):
            result=present(p,frames,frames,context_model=m)
        self.assertEqual(result['events'],expected['events']);self.assertEqual(len(result['rows']),1)
        self.assertTrue(result['explanation_failure']['detection_and_matches_preserved'])
        self.assertNotIn('contextual_explanations',result)

    def test_nearby_room_is_labeled_vicinity_not_owner_space(self):
        p,m=fixture();e=p['events'][0];e['change_type']='RASTER_DIFFERENCE';e['change_types']=['RASTER_DIFFERENCE']
        e['reference_geometry']=[dict(bbox=[101.,24.,103.,26.],status='PROJECTED')]
        p['interpretations'][0].update(facets=[],room_name='')
        p['reference_context_revalidation']['wall_sections']=[dict(wall_id='w',axis_native=[[95,5],[95,45]],
            sides=[dict(context_id=2)],source_ids=['original-wall'])]
        result=present(p,SimpleNamespace(page_index=0),SimpleNamespace(page_index=0),context_model=m)
        self.assertIn('침실 인근(귀속 미확정)',result['rows'][0]['공간'])
        self.assertEqual(result['interpretations'][0]['room_name'],'')
        self.assertEqual(result['interpretations'][0]['contextual_explanation_evidence']['vicinity_only_context_ids'],[2])


if __name__=='__main__':unittest.main()
