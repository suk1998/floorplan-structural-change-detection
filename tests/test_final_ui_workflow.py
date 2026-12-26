import unittest
from types import SimpleNamespace
from unittest.mock import patch
from floorplan_change.ui.final_workflow import sync_inputs,accept_roi,reset_analysis,valid_bounds,bounds_from_selection,analyze,live_baseline


class FinalUIWorkflowTests(unittest.TestCase):
    def frames(self):return SimpleNamespace(frame_id='ref',source_sha256='r'),SimpleNamespace(frame_id='target',source_sha256='t')

    def test_adding_target_keeps_current_reference_understanding(self):
        r,t=self.frames();s=dict(understanding='existing',understanding_frame='ref')
        with patch('floorplan_change.ui.final_workflow.default_config',return_value=SimpleNamespace(roi=(.1,.1,.9,.9))):sync_inputs(s,r,t)
        self.assertEqual(s['understanding'],'existing');self.assertIsNone(s['confirmed_roi'])

    def test_page_changes_reset_results_and_only_target_change_resets_roi(self):
        r,t=self.frames();s={}
        with patch('floorplan_change.ui.final_workflow.default_config',return_value=SimpleNamespace(roi=(.1,.1,.9,.9))):
            sync_inputs(s,r,t);s.update(confirmed_roi=(.2,.2,.8,.8),comparison='old',understanding='old',understanding_frame='ref')
            r.frame_id='ref-page-2';sync_inputs(s,r,t)
            self.assertNotIn('comparison',s);self.assertNotIn('understanding',s);self.assertEqual(s['confirmed_roi'],(.2,.2,.8,.8))
            s['comparison']='other';t.frame_id='target-page-2';sync_inputs(s,r,t)
            self.assertIsNone(s['confirmed_roi']);self.assertNotIn('comparison',s)

    def test_wrong_or_duplicate_roi_event_cannot_change_scope(self):
        s=dict(draft_roi=(.1,.1,.9,.9),confirmed_roi=(.1,.1,.9,.9),comparison='old')
        event=dict(image_id='wrong',event_id='1',state='complete',points=[[.2,.2],[.8,.2],[.8,.8],[.2,.8]])
        self.assertFalse(accept_roi(s,event,'current'));self.assertEqual(s['comparison'],'old')
        event['image_id']='current';self.assertTrue(accept_roi(s,event,'current'));self.assertIsNone(s['confirmed_roi']);self.assertNotIn('comparison',s)
        self.assertFalse(accept_roi(s,event,'current'))
        self.assertTrue(accept_roi(s,dict(image_id='current',event_id='2',state='cleared'),'current'));self.assertIsNone(s['draft_roi'])

    def test_invalid_and_nonfinite_rois_are_rejected(self):
        for b in [(0,0,0,1),(0,0,float('nan'),1),(-.1,0,1,1),(0,0,1,2),None]:self.assertFalse(valid_bounds(b))
        self.assertIsNone(bounds_from_selection(dict(state='complete',points=[[0,0]])))
        self.assertEqual(bounds_from_selection(dict(state='complete',points=[[.1,.1],[.9,.1],[.9,.9],[.1,.9]])),(.1,.1,.9,.9))

    def test_live_provider_calls_live_existing_engine_without_completed_result_cache(self):
        with patch('floorplan_change.ui.final_workflow.existing_live_baseline',return_value=({'text_observation_evidence':{'status':'EXACT_INPUT_CACHE'}},'g')) as method:
            p,g,audit=live_baseline('r','t',['one','two'],'cfg')
        method.assert_called_once_with('r','t',['one','two'],config='cfg')
        self.assertFalse(audit['saved_change_result_used']);self.assertTrue(audit['raster_executed_on_current_frames'])

    def test_different_uploaded_bytes_are_rejected_before_analysis(self):
        r,t=self.frames()
        with patch('floorplan_change.ui.final_workflow.compare') as method:
            with self.assertRaises(ValueError):analyze(r,t,[('a.pdf',b'x'),('b.pdf',b'y')],(.1,.1,.9,.9))
        method.assert_not_called()


if __name__=='__main__':unittest.main()
