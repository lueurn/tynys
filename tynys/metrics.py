"""
How we measure quality. Everything is computed PER PARTICIPANT (one score per
person), because the decision "refer for a TB test or not" is made per person.

Main numbers:
  * AUROC - probability that a randomly chosen TB patient gets a higher score
    than a randomly chosen person without TB. 0.5 = coin toss, 1.0 = perfect.
  * Sensitivity - share of TB patients the app sends for testing.
  * Specificity - share of people without TB the app does NOT send.
  The WHO target for a triage test: sensitivity >= 90% and specificity >= 70%.
  * 95% confidence intervals by bootstrap: resample the participants 1000
    times with replacement and look at how much the number moves.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def auroc(y, score) -> float:
    """Area under the ROC curve via the rank (Mann-Whitney) formula.

    Rank all scores from lowest (rank 1) to highest; ties share the average
    rank. AUROC = (sum of ranks of positives - n_pos*(n_pos+1)/2) / (n_pos*n_neg).
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):                       # average ranks for tied scores
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve(y, score):
    """False-positive rate, true-positive rate and the threshold for each point."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=np.float64)
    thresholds = np.unique(s)[::-1]
    tpr, fpr = [0.0], [0.0]
    for t in thresholds:
        pred = s >= t
        tpr.append(float((pred & (y == 1)).sum() / max(1, (y == 1).sum())))
        fpr.append(float((pred & (y == 0)).sum() / max(1, (y == 0).sum())))
    return np.array(fpr), np.array(tpr), np.concatenate([[np.inf], thresholds])


def sens_spec(y, score, threshold) -> tuple[float, float]:
    y = np.asarray(y).astype(int)
    pred = np.asarray(score) >= threshold
    sens = float((pred & (y == 1)).sum() / max(1, (y == 1).sum()))
    spec = float((~pred & (y == 0)).sum() / max(1, (y == 0).sum()))
    return sens, spec


def threshold_for_sensitivity(y, score, target=C.WHO_TPP_MIN_SENSITIVITY) -> float:
    """The HIGHEST threshold that still sends at least `target` of TB patients
    for testing. Higher threshold = fewer unnecessary referrals."""
    y = np.asarray(y).astype(int)
    pos_scores = np.sort(np.asarray(score, dtype=np.float64)[y == 1])
    if len(pos_scores) == 0:
        return float("nan")
    # we may miss at most floor((1-target)*n_pos) positives
    allowed_misses = int(np.floor((1.0 - target) * len(pos_scores) + 1e-9))
    return float(pos_scores[allowed_misses])


def brier(y, prob) -> float:
    """Mean squared error of probabilities (lower is better, 0 = perfect)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def bootstrap_ci(y, score, fn, n_boot=1000, seed=C.SEED, alpha=0.05):
    """(low, high) confidence interval of fn(y, score) by resampling people."""
    y = np.asarray(y)
    s = np.asarray(score)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():     # need both classes
            continue
        values.append(fn(y[idx], s[idx]))
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def triage_impact(sens: float, spec: float, prevalence: float, n_people: int = 100) -> dict:
    """What a triage rule means for 100 people with cough (expected values).

    referred  = TB patients caught + healthy people sent anyway
    tests_saved = people who did not need the lab test
    """
    tb = prevalence * n_people
    no_tb = n_people - tb
    caught = sens * tb
    false_alarms = (1 - spec) * no_tb
    referred = caught + false_alarms
    return {
        "prevalence": prevalence,
        "referred_per_100": round(referred, 1),
        "tests_saved_per_100": round(n_people - referred, 1),
        "tb_caught_per_100": round(caught, 2),
        "tb_missed_per_100": round(tb - caught, 2),
    }


def summarize(y, score, prob=None, name="model", n_boot=1000) -> dict:
    """Full report for one model: AUROC (+CI), operating points, impact."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=np.float64)
    out = {
        "name": name,
        "n_participants": int(len(y)),
        "n_tb": int(y.sum()),
        "auroc": auroc(y, score),
        "auroc_ci95": bootstrap_ci(y, score, auroc, n_boot=n_boot),
        "operating_points": {},
    }
    for label, target in (("who_min_sens90", C.WHO_TPP_MIN_SENSITIVITY),
                          ("who_opt_sens95", C.WHO_TPP_OPT_SENSITIVITY)):
        t = threshold_for_sensitivity(y, score, target)
        se, sp = sens_spec(y, score, t)
        spec_fn = lambda yy, ss, t=t: sens_spec(yy, ss, t)[1]
        out["operating_points"][label] = {
            "threshold": t,
            "sensitivity": se,
            "specificity": sp,
            "specificity_ci95": bootstrap_ci(y, score, spec_fn, n_boot=n_boot),
            "meets_who_minimum": bool(se >= C.WHO_TPP_MIN_SENSITIVITY and sp >= C.WHO_TPP_MIN_SPECIFICITY),
            "impact_at_prevalence": [triage_impact(se, sp, p) for p in (0.05, 0.10, 0.20)],
        }
    if prob is not None:
        out["brier"] = brier(y, prob)
    return out
