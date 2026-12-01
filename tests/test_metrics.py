import numpy as np
from sklearn.metrics import roc_auc_score

from tynys.metrics import auroc, bootstrap_ci, sens_spec, summarize, threshold_for_sensitivity, triage_impact


def test_auroc_matches_scikit_learn_even_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    score = np.round(rng.normal(y * 0.8, 1.0), 1)       # rounding creates ties
    assert abs(auroc(y, score) - roc_auc_score(y, score)) < 1e-12


def test_auroc_extremes():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_threshold_reaches_the_target_sensitivity():
    rng = np.random.default_rng(1)
    for n_pos in (7, 10, 23, 100):
        y = np.r_[np.ones(n_pos), np.zeros(200)].astype(int)
        score = rng.normal(y, 1.0)
        t = threshold_for_sensitivity(y, score, 0.9)
        sens, _ = sens_spec(y, score, t)
        assert sens >= 0.9
        # and it is the HIGHEST such threshold: a slightly higher one is not enough
        higher = np.min(score[score > t]) if np.any(score > t) else np.inf
        assert sens_spec(y, score, higher)[0] < 0.9


def test_triage_impact_is_plain_arithmetic():
    r = triage_impact(sens=0.9, spec=0.7, prevalence=0.1)
    # 10 people with TB: 9 caught, 1 missed; 90 without TB: 27 false alarms
    assert r["tb_caught_per_100"] == 9.0
    assert r["tb_missed_per_100"] == 1.0
    assert r["referred_per_100"] == 36.0
    assert r["tests_saved_per_100"] == 64.0


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    score = rng.normal(y, 1.0)
    lo, hi = bootstrap_ci(y, score, auroc, n_boot=300)
    assert lo < auroc(y, score) < hi


def test_summary_has_who_operating_points():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 120)
    s = summarize(y, rng.normal(y, 1.0), n_boot=100)
    op = s["operating_points"]["who_min_sens90"]
    assert op["sensitivity"] >= 0.9
    assert len(op["impact_at_prevalence"]) == 3
