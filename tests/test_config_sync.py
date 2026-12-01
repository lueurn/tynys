"""The app reads its constants from app/models/pipeline_config.json, which is
written from tynys/config.py. These tests fail if the two drift apart."""
import json
import re
from pathlib import Path

from tynys import config as C

ROOT = Path(__file__).resolve().parents[1]


def test_app_config_matches_python_config():
    app_cfg = json.loads((ROOT / "app/models/pipeline_config.json").read_text())
    assert app_cfg["signal"] == C.as_dict(), \
        "app/models is out of date: re-run python -m tynys.export (or scripts/demo_pipeline.sh)"


def test_every_constant_used_by_the_app_is_exported():
    used = set()
    for js in (ROOT / "app/js").glob("*.js"):
        used |= set(re.findall(r"\b(?:s|cfg|signal)\.([A-Z][A-Z_]+)\b", js.read_text()))
    assert used, "pattern found nothing - did the JS code change style?"
    missing = used - set(C.as_dict())
    assert not missing, f"used in app/js but not exported by config.as_dict(): {missing}"


def test_derived_constants():
    assert C.CLIP_SAMPLES == 8000
    assert C.N_FRAMES == 51
    assert C.PRE_ROLL_SAMPLES < C.CLIP_SAMPLES
    assert 0 < C.MIN_ANSWERED_FRACTION <= 1
