"""Check the actual deployment interpreter from any working directory."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from deploy.environment_check import DeploymentEnvironmentError,verify_environment

if __name__=='__main__':
    try:verify_environment()
    except DeploymentEnvironmentError as exc:
        print(str(exc),file=sys.stderr)
        raise SystemExit(1)
