"""Stdlib-only startup check for the interpreter and Cloud dependency manifest."""
import importlib
from importlib import metadata,util
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
DEPENDENCY_FILES=('uv.lock','Pipfile','environment.yml','requirements.txt','pyproject.toml')
_last_log=None


class DeploymentEnvironmentError(RuntimeError):
    def __init__(self,report):
        self.report=report
        super().__init__(report['issue']+' Rebuild the Community Cloud environment from root requirements.txt; '
            'check Repository, Branch and Main file path in Manage app. Runtime pip installation is not used.')


def inspect_environment(root=ROOT,entrypoint=None):
    root=Path(root).resolve();entry=Path(entrypoint).resolve() if entrypoint else root/'deploy/streamlit_app.py'
    files=[folder/name for folder in dict.fromkeys((entry.parent,root)) for name in DEPENDENCY_FILES if (folder/name).is_file()]
    manifest=root/'requirements.txt'
    text=manifest.read_text(encoding='utf8')
    pin=re.search(r'^threadpoolctl==([^\s#]+)\s*$',text,re.MULTILINE)
    spec=util.find_spec('threadpoolctl')
    try:version=metadata.version('threadpoolctl')
    except metadata.PackageNotFoundError:version=None
    return dict(python_executable=sys.executable,python_version=sys.version.split()[0],cwd=str(Path.cwd()),
        repository_root=str(root),entrypoint=str(entry),
        dependency_files=[str(p.relative_to(root)) for p in files],
        selected_manifest=str(files[0].relative_to(root)) if files else None,
        expected_threadpoolctl=pin.group(1) if pin else None,installed_threadpoolctl=version,
        module_origin=spec.origin if spec else None,status='UNCHECKED')


def verify_environment(root=ROOT,entrypoint=None,*,log=True):
    global _last_log
    report=inspect_environment(root,entrypoint)
    if report['dependency_files']!=['requirements.txt']:
        report.update(status='MANIFEST_SELECTION_ERROR',issue='Use only the root requirements.txt for this app.')
    elif report['expected_threadpoolctl'] is None:
        report.update(status='MANIFEST_PIN_MISSING',issue='The root manifest must pin threadpoolctl.')
    elif report['module_origin'] is None or report['installed_threadpoolctl'] is None:
        report.update(status='DEPENDENCY_MISSING',issue='threadpoolctl is not installed in this Python interpreter.')
    elif report['installed_threadpoolctl']!=report['expected_threadpoolctl']:
        report.update(status='DEPENDENCY_VERSION_MISMATCH',issue='Installed threadpoolctl differs from the root manifest.')
    else:
        # Verify importability as well as distribution metadata; do not disable CPU controls.
        try:importlib.import_module('threadpoolctl')
        except ImportError as exc:
            report.update(status='DEPENDENCY_IMPORT_ERROR',issue=f'threadpoolctl cannot be imported: {exc}')
        else:report['status']='READY'
    message=json.dumps(report,ensure_ascii=False,sort_keys=True)
    if log and message!=_last_log:
        print('FSCD deployment environment: '+message,flush=True);_last_log=message
    if report['status']!='READY':raise DeploymentEnvironmentError(report)
    return report
