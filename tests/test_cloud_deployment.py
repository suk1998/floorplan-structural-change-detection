import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import URLError

import streamlit as st
import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from floorplan_change.cloud_deployment import ensure_cloud_models


ROOT = Path(__file__).resolve().parents[1]


class CloudModelTests(unittest.TestCase):
    def setUp(self):
        self.payload = b"synthetic model content"
        self.files = {
            "inference.json": (hashlib.sha256(self.payload).hexdigest(), len(self.payload))
        }
        patcher = patch("floorplan_change.cloud_deployment.MODEL_RELEASES",
                        {"test-model": ("fixed-revision", self.files)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_pinned_download_is_verified_and_existing_model_is_reused_offline(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("floorplan_change.cloud_deployment.urlopen",
                       return_value=io.BytesIO(self.payload)) as download:
                self.assertEqual(ensure_cloud_models(root), root)
                self.assertEqual(download.call_args.args[0],
                                 "https://huggingface.co/PaddlePaddle/test-model/"
                                 "resolve/fixed-revision/inference.json")
            with patch("floorplan_change.cloud_deployment.urlopen") as download:
                ensure_cloud_models(root)
                download.assert_not_called()
            self.assertEqual((root / "test-model" / "inference.json").read_bytes(), self.payload)
            self.assertEqual([path.name for path in root.iterdir()], ["test-model"])

    def test_invalid_or_interrupted_download_does_not_install_partial_model(self):
        for response in (b"short", b"x" * len(self.payload), self.payload + b"x", URLError("offline")):
            with self.subTest(response=response), TemporaryDirectory() as temporary:
                root = Path(temporary)
                kwargs = ({"side_effect": response} if isinstance(response, URLError)
                          else {"return_value": io.BytesIO(response)})
                with patch("floorplan_change.cloud_deployment.urlopen", **kwargs):
                    with self.assertRaises((ValueError, URLError)):
                        ensure_cloud_models(root)
                self.assertEqual(list(root.iterdir()), [])

    def test_failure_after_one_file_does_not_publish_a_partial_model_directory(self):
        self.files["inference.pdiparams"] = self.files["inference.json"]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("floorplan_change.cloud_deployment.urlopen",
                       side_effect=[io.BytesIO(self.payload), URLError("interrupted")]):
                with self.assertRaises(URLError):
                    ensure_cloud_models(root)
            self.assertEqual(list(root.iterdir()), [])

    def test_corrupt_existing_model_is_reported_without_overwriting_it(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "test-model"
            destination.mkdir()
            original = b"x" * len(self.payload)
            (destination / "inference.json").write_bytes(original)
            with patch("floorplan_change.cloud_deployment.urlopen") as download:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    ensure_cloud_models(root)
                download.assert_not_called()
            self.assertEqual((destination / "inference.json").read_bytes(), original)


class CloudEntrypointTests(unittest.TestCase):
    def test_cloud_upload_reaches_roi_editor_in_native_coordinates(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        image = np.full((64, 96, 3), 255, np.uint8)
        data = cv2.imencode(".png", image)[1].tobytes()
        upload = SimpleNamespace(name="synthetic.png", getvalue=lambda: data)
        with patch.dict(os.environ, {"FSCD_CLOUD_DEPLOYMENT": "1"}), \
             patch("floorplan_change.cloud_deployment.ensure_cloud_models"), \
             patch.object(st.sidebar, "file_uploader", return_value=upload), \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker:
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
            self.assertFalse(list(app.exception))
            self.assertFalse(app.error)
            picker.assert_called_once()
            self.assertEqual(picker.call_args.args[0].shape, (64, 96, 3))

    def test_cloud_entrypoint_shows_upload_warning_and_no_private_sample_option(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        with patch.dict(os.environ, {}, clear=False), \
             patch("floorplan_change.cloud_deployment.ensure_cloud_models") as provision:
            app = AppTest.from_file(str(ROOT / "deploy" / "streamlit_app.py")).run(timeout=30)
            app.run(timeout=30)
            self.assertFalse(list(app.exception))
            self.assertTrue(any("미국" in warning.value for warning in app.warning))
            self.assertEqual(len(app.get("file_uploader")), 2)
            self.assertFalse(app.checkbox)
            provision.assert_called_once()

    def test_provisioning_failure_stops_before_uploads_and_is_visible(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        with patch.dict(os.environ, {"FSCD_CLOUD_DEPLOYMENT": "1"}), \
             patch("floorplan_change.cloud_deployment.ensure_cloud_models",
                   side_effect=URLError("synthetic network failure")):
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
            self.assertFalse(list(app.exception))
            self.assertTrue(any("OCR 모델 준비 실패" in error.value for error in app.error))
            self.assertFalse(app.get("file_uploader"))


if __name__ == "__main__":
    unittest.main()
