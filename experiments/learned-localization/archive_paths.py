"""Keep measurements and runtime files separate from the published sources."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCENARIOS = Path(os.environ.get("VT_SCENARIO_DIR", REPO / "data/development/scenarios")).resolve()
HERE = Path(
    os.environ.get("VT_LOCALIZATION_DIR", REPO / "runs/geometry-conditioned-localization-20261207")
).resolve()
ARCH = Path(
    os.environ.get(
        "VT_FINGERPRINT_DIR", REPO / "runs/pointnet-vt-matching/noise_obstacles_R1_R2_L_from1m_v1"
    )
).resolve()
TRAIN_MAP_NOISE = (0.04, 0.22, 0.46)
VALIDATION_MAP_NOISE = (0.0, 0.035, 0.18, 0.48)
sys.path[1:1] = [str(REPO / "scripts"), str(REPO / "src")]
