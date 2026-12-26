import csv,io,unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from shapely.geometry import LineString
from floorplan_change.quality_fusion.observations import domain,compatible
from floorplan_change.quality_fusion.relations import assign_objects
from floorplan_change.quality_fusion.properties import interval_properties,reassess
from floorplan_change.quality_fusion.presentation import classify,present,export_csv,COLUMNS
from floorplan_change.quality_fusion.text import native_text_changes


class QualityFusionTests(unittest.TestCase):
    def test_position_overlap_does_not_equate_space_name_to_dimension(self):
        anchors=[dict(anchor_id='room',kind='SPACE_NAME',bbox=[0,0,20,10])]
        space=domain('name',[1,1,18,9],anchors)
        dimension=domain('1,234',[1,1,18,9],[])
        self.assertFalse(compatible(space,dimension))
        self.assertEqual(space['kind'],'SPACE_NAME');self.assertEqual(dimension['kind'],'DIMENSION')

    def test_circle_component_is_not_a_dimension_outside_its_frame(self):
        anchor=dict(anchor_id='code',kind='CIRCULAR_CODE',bbox=[0,0,20,20])
        self.assertEqual(domain('2',[8,1,12,8],[anchor])['kind'],'CIRCULAR_CODE')
        self.assertEqual(domain('2',[30,1,34,8],[anchor])['kind'],'DIMENSION')
        self.assertEqual(domain('label',[30,1,34,8],[anchor])['kind'],'GENERAL_TEXT')

    def test_ambiguous_composition_union_cannot_bias_global_object_choice(self):
        a=dict(anchor_id='s',kind='CIRCULAR_CODE',center=[0,0],radius=10.,parts=[dict(source_id='p',native_primitive_id='p',resolution='EXACT_PRIMITIVE')],
            composition_candidates=[{'source_id':'alt1'},{'source_id':'alt2'}])
        objects=[dict(object_id=str(i),role='WINDOW_CANDIDATE',source_ids=ids,_shape=LineString([[x,0],[x,10]]))
            for i,(x,ids) in enumerate(((2,[]),(25,['p'])))]
        ledger,_=assign_objects([a],SimpleNamespace(h=10.),SimpleNamespace(),dict(objects=objects,unit=10.,walls=[],grid={'cell_size_native_px':1}),enabled=False)
        self.assertEqual(ledger['bindings'][0]['object_id'],'0')
        self.assertTrue(ledger['ambiguous_source_union_not_used_as_positive_vote'])
        self.assertTrue(a['parts'])

    def test_reversed_endpoints_are_stable_and_real_length_is_measured(self):
        stable=interval_properties([[0,0],[10,0]],[[10,0],[0,0]],np.eye(3))
        self.assertEqual(stable['status'],'SOURCE_INTERVAL_PROPERTIES_STABLE')
        change=interval_properties([[0,0],[10,0]],[[0,2],[15,2]],np.eye(3))
        self.assertEqual(change['delta_length_native_px'],5.)
        self.assertEqual(change['normal_displacement_native_px'],2.)
        self.assertFalse(change['event_envelope_used_as_object_extent'])

    def test_radial_leaf_rotation_does_not_prove_wall_gap_movement(self):
        aa=[[dict(anchor_id='r',kind='CIRCULAR_CODE',reading='X/1',constraint_binding={'object_id':'r'})],
            [dict(anchor_id='t',kind='CIRCULAR_CODE',reading='X/1',constraint_binding={'object_id':'t'})]]
        mm=[dict(objects=[dict(object_id=k,kind='RADIAL',role='DOOR_CANDIDATE',source_ids=['source'],span_native=s)])
            for k,s in [('r',[[0,0],[10,0]]),('t',[[0,0],[0,10]])]]
        ledger=reassess([], [dict(status='ACCEPTED_CORRESPONDENCE_CANDIDATE',pair_id='p',reference_anchor_id='r',target_anchor_id='t')],aa,mm,
            SimpleNamespace(reference_to_target=SimpleNamespace(matrix=np.eye(3))))
        self.assertFalse(ledger[0]['physical_property_change_supported'])
        self.assertIn('ORIENTATION',str(ledger[0]['change_types']))

    def test_nearby_residual_alone_is_not_verified_object_resize(self):
        e=dict(change_type='COMPOSED_LOCAL_GEOMETRY_CHANGED')
        s=dict(facets=[dict(kind='PAIRED_SYMBOL_OBJECT',change_types=['COMPOSED_LOCAL_GEOMETRY_CHANGED'])])
        self.assertEqual(classify(e,s)[0],'해석 미확정')
        e['change_types']=['RASTER_DIFFERENCE']
        self.assertEqual(classify(e,s)[0],'구조 변경 후보')

    def test_verified_digit_component_does_not_require_invented_type_reading(self):
        e=dict(change_type='SYMBOL_CONTENT_CHANGED')
        s=dict(facets=[dict(kind='PAIRED_SYMBOL_OBJECT',change_types=['SYMBOL_CONTENT_CHANGED'],glyph_change_supported=True)])
        self.assertEqual(classify(e,s)[0],'표기 변경 확인')

    def test_six_column_contract(self):
        rows=[dict(zip(COLUMNS,[1,'space','object','type','detail','해석 미확정']))]
        loaded=list(csv.DictReader(io.StringIO(export_csv(rows).decode('utf-8-sig'))))
        self.assertEqual(list(loaded[0]),COLUMNS)

    def test_weak_OCR_and_reversed_numeric_views_are_not_confirmed_digits(self):
        for after,score,reason in [('998',.5,'LOW_TARGET_READING_SCORE'),('321',.99,'REVERSED_DIGIT_SEQUENCE_ORIENTATION_AMBIGUITY')]:
            row=dict(entity_id='word',native_before='123',chosen_after=after,chosen_ocr_observation_id='ocr',status='CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT',
                reference_bbox=[0,0,20,10],target_bbox=[0,0,20,10])
            ocr=[dict(observation_id='ocr',raw_text=after,native_bbox_xyxy_edge=[0,0,20,10],frame_role='TARGET',engine_score=score)]
            index=SimpleNamespace(text={'words':[dict(text='123',bbox_native=[0,0,20,10])]})
            with patch('floorplan_change.quality_fusion.text.previous_compare',side_effect=[([],[]),([],[]),([],[]),([],[row]),([],[])]):
                _,audits,_,_=native_text_changes(None,None,(index,index),ocr,None,None,None,[],[],[])
            self.assertIn(reason,audits[0]['reading_support_rejections'])
            self.assertNotEqual(audits[0]['status'],'CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT')


if __name__=='__main__':unittest.main()
