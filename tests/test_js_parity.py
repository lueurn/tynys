"""
Python and JavaScript must compute EXACTLY the same thing.

The phone app re-implements the signal processing (app/js/dsp.js), the WAV
reader (app/js/wav.js) and the logistic regression (app/js/screening.js).
These tests feed identical inputs to both and compare the outputs. If someone
changes one twin and forgets the other, a test fails.
(The neural networks need no such test: both sides run the same .onnx file;
tests/e2e/app.e2e.mjs checks the complete chain in a real browser.)
"""
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tynys import config as C
from tynys.adapters.synthetic import demo_recording, recording, synthetic_cough, synthetic_other
from tynys.audio import frame_energy_db, resample
from tynys.pipeline import Screener
from tynys.segment import extract_clips

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def run_js(tmp_path, cases=None, regressions=(), wavs=()):
    job = {"cfg": C.as_dict(), "cases": [], "regressions": list(regressions), "wavs": list(wavs)}
    for name, (x, sr) in (cases or {}).items():
        np.asarray(x, dtype="<f4").tofile(tmp_path / f"{name}.in.f32")
        job["cases"].append({"name": name, "sampleRate": sr})
    (tmp_path / "job.json").write_text(json.dumps(job))
    subprocess.run([NODE, str(ROOT / "tests/js/parity_runner.mjs"), str(tmp_path)], check=True, cwd=ROOT)
    return json.loads((tmp_path / "results.json").read_text())


def signals():
    rng = np.random.default_rng(1)
    sounds = [synthetic_cough(rng) for _ in range(3)] + [synthetic_other(rng), synthetic_cough(rng)]
    x16 = recording(rng, sounds, seconds=7.0)
    return {
        "phone48k": (demo_recording(np.random.default_rng(2)), 48_000),
        "native16k": (x16, 16_000),
        "cd44k": (resample(x16, 16_000, 44_100), 44_100),
        "narrow8k": (resample(x16, 16_000, 8_000), 8_000),
        "loud": (np.clip(x16 * 20, -1, 1), 16_000),
        "silence": (np.zeros(16_000, dtype=np.float32), 16_000),
        "too_short": (np.zeros(100, dtype=np.float32), 16_000),
    }


def test_signal_processing_is_identical(tmp_path):
    cases = signals()
    js = run_js(tmp_path, cases)
    for name, (x, sr) in cases.items():
        x16 = resample(x, sr, C.SAMPLE_RATE)
        js_x16 = np.fromfile(tmp_path / f"{name}.x16.f32", dtype="<f4")
        assert js_x16.shape == x16.shape, name
        assert np.max(np.abs(js_x16 - x16), initial=0) < 1e-6, f"{name}: resampling differs"

        energy = frame_energy_db(x16)
        js_energy = np.fromfile(tmp_path / f"{name}.energy.f64", dtype="<f8")
        assert np.allclose(js_energy, energy, atol=1e-6), f"{name}: frame energies differ"

        events, clips, noise_db = extract_clips(x16, max_clips=C.MAX_COUGHS_PER_SESSION)
        result = js["cases"][name]
        assert math.isclose(result["noiseDb"], noise_db, abs_tol=1e-6), name
        assert [e["onsetSample"] for e in result["events"]] == [e.onset_sample for e in events], name
        assert [e["lengthFrames"] for e in result["events"]] == [e.length_frames for e in events], name
        js_clips = np.fromfile(tmp_path / f"{name}.clips.f32", dtype="<f4").reshape(-1, C.CLIP_SAMPLES)
        assert js_clips.shape == clips.shape, name
        assert np.max(np.abs(js_clips - clips), initial=0) < 1e-6, f"{name}: clips differ"


def test_regression_is_identical(tmp_path):
    rng = np.random.default_rng(3)
    features = ["age", "bmi", "fever", "night_sweats", "audio_score"]
    spec = {
        "features": features,
        "median": {f: float(rng.normal()) for f in features},
        "mean": {f: float(rng.normal()) for f in features},
        "std": {f: float(rng.uniform(0.5, 2)) for f in features},
        "coef": {f: float(rng.normal()) for f in features},
        "intercept": -1.2,
    }
    answers = [
        {"age": 40, "bmi": 17.5, "fever": 1, "night_sweats": 0, "audio_score": 0.3},
        {"age": None, "bmi": 22.0, "fever": True, "night_sweats": False, "audio_score": -1.0},
        {"audio_score": 2.0},                                 # nothing answered
        {"age": "unknown", "bmi": 30, "audio_score": 0.0},    # text is not an answer
    ]
    js = run_js(tmp_path, regressions=[{"spec": spec, "answers": a} for a in answers])
    for a, r in zip(answers, js["regressions"]):
        z, contributions = Screener.regression(spec, a)
        assert math.isclose(r["z"], z, abs_tol=1e-12)
        assert [f for f, _ in r["contributions"]] == [f for f, _ in contributions]
        assert np.allclose([p for _, p in r["contributions"]], [p for _, p in contributions], atol=1e-12)
        assert math.isclose(r["answeredFraction"], Screener.answered_fraction(spec, a))


@pytest.mark.parametrize("subtype,channels", [("PCM_16", 1), ("PCM_24", 1), ("PCM_32", 2),
                                              ("FLOAT", 1), ("PCM_U8", 1), ("PCM_16", 2)])
def test_wav_reader_is_identical(tmp_path, subtype, channels):
    rng = np.random.default_rng(4)
    data = (rng.uniform(-0.9, 0.9, size=(4000, channels))).astype(np.float32)
    name = f"t_{subtype}_{channels}.wav"
    sf.write(tmp_path / name, data, 44_100, subtype=subtype)
    js = run_js(tmp_path, wavs=[name])
    expected, sr = sf.read(tmp_path / name, dtype="float32", always_2d=True)
    expected = expected.mean(axis=1)
    got = np.fromfile(tmp_path / f"{name}.parsed.f32", dtype="<f4")
    assert js["wavs"][name]["sampleRate"] == sr
    assert np.max(np.abs(got - expected)) < 1e-7
