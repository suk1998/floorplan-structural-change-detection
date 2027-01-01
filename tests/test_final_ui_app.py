"""Input/state/error checks for the final UI; detection itself is not stubbed."""
from pathlib import Path
import unittest
from unittest.mock import patch
import pymupdf
from streamlit.testing.v1 import AppTest
from streamlit.runtime.uploaded_file_manager import UploadedFile,UploadedFileRec
from streamlit.proto.Common_pb2 import FileURLs

APP=Path(__file__).resolve().parents[1]/'fscd_app.py'
DEPLOY_APP=Path(__file__).resolve().parents[1]/'deploy/streamlit_app.py'


def pdf(pages=1,password=None):
    with pymupdf.open() as doc:
        for index in range(pages):
            page=doc.new_page(width=300,height=200);page.insert_text((30,40),f'PDF page {index+1}')
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,owner_pw='owner',user_pw=password) if password else doc.tobytes()


def upload(data,name):return UploadedFile(UploadedFileRec(name,name,'application/pdf',data),FileURLs())


class FinalUIAppTests(unittest.TestCase):
    def app(self):return AppTest.from_file(str(APP),default_timeout=30).run()

    def test_repeated_reference_understanding_reuses_same_uploaded_observations(self):
        from test_runtime_observations import symbol_pdf
        from floorplan_change.runtime_observations import prepare
        data,_=symbol_pdf();ref=upload(data,'reference.pdf')
        with patch('streamlit.file_uploader',side_effect=lambda label,**kw:ref if label=='승인도 PDF' else None),patch(
            'floorplan_change.ui.final_workflow.prepare',wraps=prepare) as observed:
            app=self.app();app.button(key='understand').click().run()
            self.assertFalse(app.exception);self.assertEqual(observed.call_count,1)
            labels=[s['candidate'] for s in app.session_state.understanding.labels]
            app.button(key='understand').click().run()
            self.assertFalse(app.exception);self.assertEqual(observed.call_count,1)
            self.assertEqual(labels,[s['candidate'] for s in app.session_state.understanding.labels])
            self.assertEqual(app.session_state._reference_cache_profile['stage_calls']['reference_understanding_cache'],1)

    def test_empty_inputs_only_offer_upload_and_disabled_actions(self):
        app=self.app();self.assertFalse(app.exception)
        self.assertEqual(len(app.get('file_uploader')),2)
        self.assertTrue(app.button(key='understand').disabled);self.assertTrue(app.button(key='analyze').disabled)
        self.assertFalse(app.metric);self.assertFalse(app.tabs);self.assertFalse(app.get('download_button'))
        self.assertFalse(app.expander[0].proto.expanded)
        self.assertEqual(app.session_state.project_review_status,'AWAITING_USER_REVIEW')

    def test_official_cloud_entrypoint_displays_privacy_and_ocr_notice(self):
        app=AppTest.from_file(str(DEPLOY_APP),default_timeout=30).run()
        self.assertFalse(app.exception)
        warning=' '.join(item.value for item in app.warning)
        self.assertIn('기밀·개인정보가 포함된 도면',warning)
        self.assertIn('100 MB',warning)
        self.assertTrue(any('한글 인식은 보장하지 않습니다' in item.value for item in app.caption))
        self.assertEqual(len(app.get('file_uploader')),2)
        self.assertFalse(app.checkbox)

    def test_cloud_ui_labels_are_not_mojibake(self):
        source=APP.read_text(encoding='utf-8')
        self.assertNotIn('???',source)
        self.assertIn('성능 진단 JSON 내보내기',source)

    def test_pages_require_roi_confirmation_and_page_change_invalidates_results(self):
        ref,target=upload(pdf(2),'reference.pdf'),upload(pdf(3),'target.pdf')
        with patch('streamlit.file_uploader',side_effect=lambda label,**kw:ref if label=='승인도 PDF' else target):
            app=self.app();self.assertFalse(app.exception)
            self.assertEqual([n.max for n in app.number_input],[2,3])
            self.assertTrue(app.button(key='analyze').disabled)
            app.button(key='confirm_roi').click().run();self.assertFalse(app.button(key='analyze').disabled)
            app.session_state.comparison={'stale':True};app.session_state.geometry='stale'
            next(n for n in app.number_input if n.label=='Target 페이지').set_value(2).run()
            self.assertFalse(app.exception);self.assertNotIn('comparison',app.session_state)
            self.assertNotIn('geometry',app.session_state);self.assertIsNone(app.session_state.confirmed_roi)
            self.assertTrue(app.button(key='analyze').disabled)

    def test_corrupt_pdf_has_readable_error_without_traceback(self):
        with patch('streamlit.file_uploader',return_value=upload(b'not PDF','broken.pdf')):
            app=self.app()
        self.assertFalse(app.exception);self.assertTrue(app.error)
        self.assertTrue(app.button(key='analyze').disabled)
        self.assertIn('PDF를 불러오지 못했습니다',app.error[0].value)
        self.assertTrue(app.session_state.ui_errors)

    def test_encrypted_pdf_is_reported_as_input_error(self):
        with patch('streamlit.file_uploader',return_value=upload(pdf(password='secret'),'encrypted.pdf')):
            app=self.app()
        self.assertFalse(app.exception);self.assertTrue(app.error)
        self.assertTrue(app.button(key='understand').disabled)

    def test_removed_reference_cannot_leave_stale_understanding_on_screen(self):
        with patch('streamlit.file_uploader',return_value=None):
            app=AppTest.from_file(str(APP),default_timeout=30)
            app.session_state.understanding='stale';app.session_state.understanding_frame='old'
            app.run()
        self.assertFalse(app.exception);self.assertNotIn('understanding',app.session_state)


if __name__=='__main__':unittest.main()
