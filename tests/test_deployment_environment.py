"""Exercise manifest selection, interpreter isolation and real entrypoint startup."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import venv

from deploy.environment_check import ROOT,DeploymentEnvironmentError,inspect_environment,verify_environment


class DeploymentEnvironmentTests(unittest.TestCase):
    def test_only_root_manifest_is_selected_and_required_package_is_importable(self):
        report=verify_environment(log=False)
        self.assertEqual(report['dependency_files'],['requirements.txt'])
        self.assertEqual(report['selected_manifest'],'requirements.txt')
        self.assertEqual(report['installed_threadpoolctl'],'3.6.0')
        self.assertTrue(report['module_origin'])

    def test_core_and_optional_ocr_requirements_have_one_install_contract(self):
        root=(ROOT/'requirements.txt').read_text(encoding='utf-8').lower()
        optional=(ROOT/'requirements-ppocr-research-cpu.txt').read_text(encoding='utf-8').lower()
        self.assertIn('-r requirements-ppocr-research-cpu.txt',root)
        for name in ('paddlepaddle','paddleocr','paddlex'):
            self.assertNotIn(name,root)
            self.assertIn(name,optional)

    def test_entrypoint_manifest_shadow_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'deploy').mkdir()
            for path in (root/'requirements.txt',root/'deploy/requirements.txt'):
                path.write_text('threadpoolctl==3.6.0\n')
            with self.assertRaises(DeploymentEnvironmentError) as caught:verify_environment(root,log=False)
            self.assertEqual(caught.exception.report['status'],'MANIFEST_SELECTION_ERROR')
            self.assertEqual(Path(caught.exception.report['selected_manifest']),Path('deploy/requirements.txt'))

    def test_missing_package_reports_actual_interpreter_without_bypassing_cpu_controls(self):
        with patch('deploy.environment_check.util.find_spec',return_value=None):
            with self.assertRaises(DeploymentEnvironmentError) as caught:verify_environment(log=False)
        self.assertEqual(caught.exception.report['status'],'DEPENDENCY_MISSING')
        self.assertEqual(caught.exception.report['python_executable'],sys.executable)

    def test_wrong_version_requires_environment_rebuild(self):
        with patch('deploy.environment_check.metadata.version',return_value='0.0'):
            with self.assertRaises(DeploymentEnvironmentError) as caught:verify_environment(log=False)
        self.assertEqual(caught.exception.report['status'],'DEPENDENCY_VERSION_MISMATCH')

    def test_stdlib_check_runs_in_empty_interpreter_before_any_scientific_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            env=Path(temporary)/'empty';venv.EnvBuilder(with_pip=False).create(env)
            python=env/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
            result=subprocess.run([str(python),'-I',str(ROOT/'scripts/check_deployment.py')],cwd=temporary,capture_output=True,text=True,encoding='utf8')
        self.assertEqual(result.returncode,1,result.stdout+result.stderr)
        report=json.loads(result.stdout.split('FSCD deployment environment: ')[1].splitlines()[0])
        self.assertEqual(report['selected_manifest'],'requirements.txt')
        self.assertEqual(report['status'],'DEPENDENCY_MISSING')
        self.assertIn('root requirements.txt',result.stderr)

    def test_real_entrypoint_starts_from_unrelated_working_directory(self):
        command='from streamlit.testing.v1 import AppTest; import sys; a=AppTest.from_file(sys.argv[1],default_timeout=60).run(); assert not a.exception, list(a.exception)'
        with tempfile.TemporaryDirectory() as temporary:
            result=subprocess.run([sys.executable,'-X','utf8','-c',command,str(ROOT/'deploy/streamlit_app.py')],cwd=temporary,capture_output=True,text=True,encoding='utf8')
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('"status": "READY"',result.stdout)
