from pathlib import Path

import numpy as np
import pandas as pd

from tynys import config as C
from tynys.data import augment, balanced_weights, participant_folds


def meta_table():
    rows = []
    for p in range(40):
        label = int(p < 10)                       # 10 with TB, 30 without
        for c in range(1 + p % 7):                # different number of coughs per person
            rows.append({"participant_id": f"p{p}", "label": label, "session_id": f"p{p}|A"})
    return pd.DataFrame(rows)


def test_folds_never_split_a_person_and_keep_the_tb_share():
    meta = meta_table()
    folds = participant_folds(meta, n_splits=5, seed=0)
    assert set(folds) == set(meta.participant_id)
    per_fold_tb = pd.Series({p: l for p, l in zip(meta.participant_id, meta.label)}).groupby(folds).sum()
    assert per_fold_tb.min() == 2 and per_fold_tb.max() == 2     # 10 TB people over 5 folds


def test_balanced_weights_give_classes_and_people_equal_say():
    meta = meta_table()
    w = balanced_weights(meta)
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose(w[meta.label == 1].sum(), 0.5)
    per_person = pd.Series(w).groupby(meta.participant_id).sum()
    tb_people = per_person[[f"p{p}" for p in range(10)]]
    assert np.allclose(tb_people, tb_people.iloc[0])


def test_augment_keeps_length_and_is_finite():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(C.CLIP_SAMPLES) * 0.1).astype(np.float32)
    for _ in range(20):
        y = augment(x, rng)
        assert y.shape == x.shape and np.all(np.isfinite(y))


def test_background_noise_has_the_requested_snr():
    from tynys.data import add_background, loudest_frame_power
    rng = np.random.default_rng(1)
    x = np.zeros(C.CLIP_SAMPLES, np.float32)
    x[1000:3000] = rng.standard_normal(2000) * 0.3           # a 125 ms "cough burst"
    for snr in (5.0, 20.0, 40.0):
        y = add_background(x, rng, snr, colour=1.0, hum=False)
        noise = y - x
        measured = 10 * np.log10(loudest_frame_power(x) / np.mean(noise.astype(np.float64) ** 2))
        assert abs(measured - snr) < 0.01


def test_background_can_be_a_real_sound():
    from tynys import data
    rng = np.random.default_rng(2)
    x = (rng.standard_normal(C.CLIP_SAMPLES) * 0.1).astype(np.float32)
    sound = np.sin(np.arange(C.CLIP_SAMPLES) * 0.3).astype(np.float32)
    old = C.AUG_SOUND_PROB
    try:
        C.AUG_SOUND_PROB = 1.0                                # always pick the sound
        y = data.add_background(x, rng, 10.0, sounds=sound[None, :])
    finally:
        C.AUG_SOUND_PROB = old
    residual = (y - x).astype(np.float64)
    assert abs(np.corrcoef(residual, sound)[0, 1]) > 0.999   # the background IS that sound


def test_room_impulse_response_has_direct_sound_and_decaying_echo():
    from tynys.data import room_impulse_response
    rng = np.random.default_rng(3)
    h = room_impulse_response(rng, rt60=0.5, drr_db=3.0)
    assert h[0] == 1.0 and len(h) == int(C.SAMPLE_RATE * 0.5 * 1.2)
    echo = h[1:]
    drr = 10 * np.log10(1.0 / np.sum(echo ** 2))
    assert abs(drr - 3.0) < 1e-6                             # direct-to-echo ratio as asked
    early, late = echo[:2000], echo[-2000:]
    assert np.mean(early ** 2) > 100 * np.mean(late ** 2)    # the echo fades


def test_reverb_keeps_length_and_adds_a_tail():
    from tynys.data import add_reverb, room_impulse_response
    rng = np.random.default_rng(4)
    x = np.zeros(C.CLIP_SAMPLES, np.float32)
    x[100] = 1.0                                             # one click
    y = add_reverb(x, room_impulse_response(rng, 0.3, 0.0))
    assert y.shape == x.shape
    assert abs(y[100] - 1.0) < 1e-5 and np.abs(y[:100]).max() < 1e-5   # direct sound, nothing before it
    assert np.abs(y[2000:]).max() > 1e-4                     # echo long after the click


def test_simulated_conditions_are_reproducible():
    from tynys.data import TEST_CONDITIONS, simulate_condition
    rng = np.random.default_rng(5)
    clips = (rng.standard_normal((3, C.CLIP_SAMPLES)) * 0.1).astype(np.float32)
    for condition in TEST_CONDITIONS.values():
        a = simulate_condition(clips, seed=9, **condition)
        b = simulate_condition(clips, seed=9, **condition)
        assert a.shape == clips.shape and np.array_equal(a, b)
    assert np.array_equal(simulate_condition(clips, seed=9), clips)   # "clean" changes nothing


def test_session_success_is_binomial():
    from tynys.train_detector import session_success, threshold_for_false_accept
    assert session_success(1.0) == 1.0 and session_success(0.0) == 0.0
    assert abs(session_success(0.5) - 0.5) < 1e-12           # 3 of 5 with a fair coin
    scores = np.arange(100, dtype=float)                     # 0..99
    assert threshold_for_false_accept(scores, 0.10) == 89.0  # 10 of 100 lie above 89


def test_saved_baseline_is_used_only_for_the_same_test_set(tmp_path):
    import json
    from tynys.data import TEST_CONDITIONS
    from tynys.train_detector import load_baseline
    y = np.array([1, 0, 0, 1])
    clips = np.zeros((4, 8000), dtype=np.float32)
    saved = {"name": "detector_v0.1", "threshold_logit": 3.5,
             "robustness": {"clean": {"session_success": 0.74}},
             "measured_on": {"data": ["esc50", "coswara"], "seed": 2027, "n_test_clips": 4, "n_test_coughs": 2}}
    path = tmp_path / "detector_v0.1.json"
    path.write_text(json.dumps(saved))
    assert load_baseline(path, clips, y, ["esc50", "coswara"], 2027) == \
        {"name": "detector_v0.1", "threshold_logit": 3.5, "robustness": {"clean": {"session_success": 0.74}}}
    assert load_baseline(path, clips, y, ["esc50"], 2027) is None              # other data
    assert load_baseline(path, clips, y, ["esc50", "coswara"], 1) is None      # other split
    assert load_baseline(path, clips[:3], y[:3], ["esc50", "coswara"], 2027) is None   # other test set
    shipped = json.loads((Path(__file__).resolve().parents[1] / "docs/baselines/detector_v0.1.json").read_text())
    assert set(shipped["robustness"]) == set(TEST_CONDITIONS)
