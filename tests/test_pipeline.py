"""The complete screening (Python reference) with the models in app/models."""
from pathlib import Path

import numpy as np
import pytest

from tynys import config as C
from tynys.audio import load_audio
from tynys.pipeline import Screener, is_answered

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def screener():
    return Screener(ROOT / "app/models")


def test_sample_recording_is_screened(screener):
    r = screener.screen(load_audio(ROOT / "app/samples/sample.wav"))
    assert r["n_events"] == 6                         # 5 coughs + 1 vowel-like sound
    assert r["status"] in ("ok", "not_enough_coughs")
    if r["status"] == "ok":
        assert r["model"] == "audio_only"             # no answers given
        assert r["level"] in ("low", "medium", "high")
        assert r["refer"] == (r["risk_logit"] >= r["threshold_logit"])


def test_quality_gates(screener):
    assert screener.screen(np.zeros(3 * C.SAMPLE_RATE, np.float32))["status"] == "no_sound"
    square = np.sign(np.sin(np.arange(3 * C.SAMPLE_RATE) / 20)).astype(np.float32)
    assert screener.screen(square)["status"] == "too_loud"


def test_fusion_needs_enough_answers(screener):
    questions = [f for f in screener.fusion["features"] if f != "audio_score"]
    need = int(np.ceil(C.MIN_ANSWERED_FRACTION * len(questions)))
    enough = {f: 1.0 for f in questions[:need]}
    too_few = {f: 1.0 for f in questions[:need - 1]}
    assert screener.answered_fraction(screener.fusion, enough) >= C.MIN_ANSWERED_FRACTION
    assert screener.answered_fraction(screener.fusion, too_few) < C.MIN_ANSWERED_FRACTION
    assert screener.answered_fraction(screener.fusion, None) == 0.0


def test_what_counts_as_an_answer():
    assert is_answered(0) and is_answered(1.5) and is_answered(False)
    assert not is_answered(None) and not is_answered(float("nan")) and not is_answered("yes")
