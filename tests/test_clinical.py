import json

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from tynys.clinical import (SIGNS, SignedLogistic, Standardised, available_features, export_model, fit_logistic,
                            questions_vs_tb)
from tynys.pipeline import Screener


def table(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    X = pd.DataFrame({
        "age": rng.normal(40, 12, n),
        "bmi": rng.normal(22 - 2 * y, 3),
        "night_sweats": (rng.random(n) < 0.2 + 0.4 * y).astype(float),
        "audio_score": rng.normal(y * 0.7, 1.0),
    })
    X.loc[rng.random(n) < 0.1, "bmi"] = np.nan                 # some answers missing
    groups = np.array([f"p{i}" for i in range(n)])
    return X, y, groups


def test_the_phone_formula_reproduces_python(tmp_path):
    """export_model -> JSON -> the regression used by the app must give
    exactly the Python model's decision_function, including median imputation."""
    X, y, groups = table()
    prep, model = fit_logistic(X, y, groups)
    spec = export_model(prep, model, 0.0, 1.0, tmp_path / "m.json", {})
    assert json.loads((tmp_path / "m.json").read_text()) == spec
    expected = model.decision_function(prep.transform(X))
    for i in range(0, len(X), 17):
        values = {k: (None if pd.isna(v) else float(v)) for k, v in X.iloc[i].items()}
        z, contributions = Screener.regression(spec, values)
        assert abs(z - expected[i]) < 1e-9
        assert abs(sum(p for _, p in contributions) + spec["intercept"] - z) < 1e-9


def test_standardised_uses_training_medians():
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0]})
    prep = Standardised().fit(X)
    assert prep.median["a"] == 2.0
    z = prep.transform(pd.DataFrame({"a": [np.nan]}))
    assert np.isfinite(z).all()


def test_questions_with_too_few_answers_are_not_used():
    clinical = pd.DataFrame({"age": [30, 40, None, 50], "fever": [None, None, None, 1.0],
                             "weight_loss": [1.0, 0.0, 1.0, None]})
    assert available_features(clinical) == ["age", "weight_loss"]      # fever: only 1 of 4 answered


def test_without_sign_rules_the_fit_equals_scikit_learn():
    """Our L-BFGS-B fit minimises the same objective as scikit-learn."""
    X, y, _ = table(n=400, seed=1)
    Z = Standardised().fit(X).transform(X)
    for c in (0.01, 0.3, 10.0):
        ours = SignedLogistic(C=c).fit(Z, y)
        ref = LogisticRegression(C=c, tol=1e-12, max_iter=100000).fit(Z, y)
        assert np.allclose(ours.coef_, ref.coef_, atol=1e-5)
        assert np.allclose(ours.intercept_, ref.intercept_, atol=1e-5)


def symptom_table(n=600, seed=2):
    """A cohort where, by chance, people who cough up blood have LESS TB."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    X = pd.DataFrame({
        "age": rng.normal(40, 12, n),
        "bmi": rng.normal(22 - 2 * y, 3),
        "haemoptysis": (rng.random(n) < 0.15 - 0.10 * y).astype(float),
        "night_sweats": (rng.random(n) < 0.2 + 0.4 * y).astype(float),
        "audio_score": rng.normal(y * 0.7, 1.0),
    })
    return X, y, np.array([f"p{i}" for i in range(n)])


def test_sign_rules_hold():
    X, y, groups = symptom_table()
    _, free = fit_logistic(X, y, groups, sign_rules=False)
    _, ruled = fit_logistic(X, y, groups)
    w_free = dict(zip(X.columns, free.coef_[0]))
    w = dict(zip(X.columns, ruled.coef_[0]))
    assert w_free["haemoptysis"] < 0                      # what the data alone say
    assert w["haemoptysis"] == 0.0                        # the rule: never lowers the risk
    for col, weight in w.items():
        assert SIGNS[col] * weight >= 0                   # every limit holds
    assert w["night_sweats"] > 0 and w["audio_score"] > 0 and w["bmi"] < 0


def test_export_records_the_sign_rules(tmp_path):
    X, y, groups = symptom_table()
    prep, model = fit_logistic(X, y, groups)
    spec = export_model(prep, model, 0.0, 1.0, tmp_path / "m.json", {})
    assert spec["sign_rules"] == {c: SIGNS[c] for c in X.columns}
    _, free = fit_logistic(X, y, groups, sign_rules=False)
    assert set(export_model(prep, free, 0.0, 1.0, tmp_path / "f.json", {})["sign_rules"].values()) == {0}


def test_questions_vs_tb_counts_people_not_recordings():
    table = pd.DataFrame({"participant_id": ["a", "a", "b", "c", "d"],     # "a" has two recordings
                          "label": [1, 1, 0, 1, 0],
                          "fever": [1.0, 1.0, 1.0, 0.0, np.nan],
                          "age": [30, 30, 40, 50, 60]})
    q = questions_vs_tb(table, ["fever", "age"])
    assert set(q) == {"fever"}                                              # age is not yes/no
    assert (q["fever"]["n_yes"], q["fever"]["tb_yes"], q["fever"]["n_no"], q["fever"]["tb_no"]) == (2, 1, 1, 1)
    assert q["fever"]["not_answered"] == 1 and 0 <= q["fever"]["fisher_p"] <= 1
