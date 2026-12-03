"""Community Cloud entrypoint; run from the repository root."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["FSCD_CLOUD_DEPLOYMENT"] = "1"
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
