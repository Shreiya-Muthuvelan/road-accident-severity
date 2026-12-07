"""Shared helpers. Importing this package puts the project's own train/ and src/
folders on sys.path so the dashboard reuses the training code instead of copying it."""
import sys
from pathlib import Path

DASH_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = DASH_ROOT.parent

for _p in (REPO_ROOT / "train", REPO_ROOT / "src", REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

MODEL_DIR = DASH_ROOT / "model"
ARTIFACT_PATH = MODEL_DIR / "severity_model.pkl"
META_PATH = MODEL_DIR / "model_meta.json"
