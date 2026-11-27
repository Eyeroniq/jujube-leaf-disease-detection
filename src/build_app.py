"""Build the Streamlit app's model artifacts (after Parts 1 and 2).

  app/artifacts/five_class_calibration.json  temperature (VAL) + unknown threshold tau (VAL, 95 % kept)
  app/artifacts/mm_heads_SIMULATED.pkl       3-class image / text / fusion heads (SIMULATED pairing)

Run:  .venv\\Scripts\\python.exe -I src/build_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import seed_everything
from inference import build_app_artifacts, build_five_class_calibration

if __name__ == "__main__":
    seed_everything(0)
    print(build_five_class_calibration())
    build_app_artifacts()
    print("app artifacts written to app/artifacts/")
