"""Community Cloud entrypoint; run from the repository root."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.environment_check import verify_environment
verify_environment()
from floorplan_change.cpu_runtime import configure_environment
configure_environment()
os.environ["FSCD_CLOUD_DEPLOYMENT"] = "1"
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
runpy.run_path(str(ROOT / "fscd_app.py"), run_name="__main__")
