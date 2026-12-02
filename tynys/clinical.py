"""
Clinical questions + cough score -> one TB risk (logistic regression).

The CODA TB DREAM Challenge showed that cough sound alone is weak
(best AUROC 0.74) and that adding a few routine questions helps a lot
(best 0.83). A feldsher asks these questions anyway, so Tynys uses both.

Model: logistic regression. Each answer x_i is standardised
z_i = (x_i - mean_i) / std_i and the risk is
        p = sigmoid(b + w_1*z_1 + ... + w_n*z_n + w_audio*z_audio).
It is transparent: the product w_i*z_i is exactly how much each answer pushed
the risk up or down, which the app shows to the health worker ("why?").

Sign rules. Some answers are known from medicine to point one way: coughing
up blood, fever or night sweats never make TB LESS likely, a low body-mass
index never makes it less likely either. A small cohort can still show the
opposite by chance (in the Zambia data 3 of the 38 people who coughed up
blood had TB, fewer than among the others), and the app would then tell a
health worker "coughing blood: yes - lowered the risk". So the weights are
fitted with these signs as hard limits (SIGNS below); the data only decide
how strong each answer is. `--no-sign-rules` fits without the limits, for
the comparison in the documentation.

Usage (after train_tb.py produced out-of-fold cough scores):
    python -m tynys.clinical --sessions runs/tb_cv/oof_sessions.csv \
        --clinical data/clips/zambia/clinical.csv --out runs/fusion
    python -m tynys.clinical --sessions runs/tb_cv/oof_sessions.csv \
        --clinical data/clips/zambia/clinical.csv --out runs/fusion_no_sign_rules --no-sign-rules
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import fisher_exact

from . import config as C
from .metrics import auroc, sens_spec, summarize, threshold_for_sensitivity

# The questions asked in the app. Every adapter maps its dataset onto these names.
FEATURES = [
    "age",            # years
    "sex_male",       # 1 = male, 0 = female
    "bmi",            # body-mass index, kg/m^2 (app computes it from weight and height)
    "cough_weeks",    # how long the cough has lasted, in weeks
    "haemoptysis",    # coughing up blood (1/0)
    "fever",          # (1/0)
    "night_sweats",   # (1/0)
    "weight_loss",    # (1/0)
    "chest_pain",     # (1/0)
    "short_breath",   # (1/0)
    "prev_tb",        # had TB before (1/0)
    "smoker",         # currently smokes (1/0)
]

# Which way an answer may push the risk: +1 = only up (or not at all),
# -1 = only down (or not at all), 0 = the data decide. Medical knowledge, set
# before training and never tuned on the data: the symptoms and risk factors
# that national and WHO screening lists name for TB can only raise the risk;
# a higher body-mass index can only lower it (undernutrition is a TB risk
# factor); a more TB-like cough score can only raise it. Age and sex: free.
SIGNS = {
    "age": 0, "sex_male": 0, "bmi": -1,
    "cough_weeks": +1, "haemoptysis": +1, "fever": +1, "night_sweats": +1, "weight_loss": +1,
    "chest_pain": +1, "short_breath": +1, "prev_tb": +1, "smoker": +1,
    "audio_score": +1,
}


def available_features(clinical: pd.DataFrame) -> list[str]:
    """Use only questions that this dataset actually recorded (>= 50% answered)."""
    return [f for f in FEATURES if f in clinical.columns and clinical[f].notna().mean() >= 0.5]


class Standardised:
    """Median imputation + standardisation, fitted on TRAINING rows only."""

    def fit(self, X: pd.DataFrame):
        self.columns = list(X.columns)
        self.median = X.median(numeric_only=True).fillna(0.0)
        filled = X.fillna(self.median)
        self.mean = filled.mean()
        self.std = filled.std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        filled = X[self.columns].fillna(self.median)
        return ((filled - self.mean) / self.std).to_numpy(dtype=np.float64)


class SignedLogistic:
    """L2-regularised logistic regression whose weights may be limited in sign.

    It minimises exactly what scikit-learn's LogisticRegression(C=C) minimises,
        0.5 * sum(w_i^2) + C * sum over rows of log-loss,     (bias b not penalised)
    with the L-BFGS-B method, which accepts limits such as w_i >= 0.
    With no limits it gives scikit-learn's weights (tests/test_clinical.py).
    """

    def __init__(self, C: float = 1.0, signs=None):
        self.C = C
        self.signs = signs              # one of -1 / 0 / +1 per column, or None = no limits

    def fit(self, Z: np.ndarray, y: np.ndarray):
        n, d = Z.shape
        y = np.asarray(y, dtype=np.float64)
        signs = np.zeros(d, dtype=int) if self.signs is None else np.asarray(self.signs, dtype=int)

        def loss_and_gradient(theta):
            w, b = theta[:d], theta[d]
            t = Z @ w + b                                   # logits
            loss = np.logaddexp(0.0, t) - y * t             # log-loss, computed without overflow
            g = expit(t) - y                                # d loss / d logit
            value = 0.5 * w @ w + self.C * loss.sum()
            grad = np.concatenate([w + self.C * (Z.T @ g), [self.C * g.sum()]])
            return value, grad

        limits = {1: (0.0, None), -1: (None, 0.0), 0: (None, None)}
        bounds = [limits[int(s)] for s in signs] + [(None, None)]
        res = minimize(loss_and_gradient, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 20000, "ftol": 1e-14, "gtol": 1e-9})
        self.coef_ = res.x[:d].reshape(1, d)
        self.intercept_ = res.x[d:].copy()
        self.signs = signs
        return self

    def decision_function(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.coef_[0] + self.intercept_[0]


def signs_for(columns, sign_rules: bool = True) -> np.ndarray:
    """The SIGNS of these columns (all 0 = free when sign_rules is False)."""
    return np.array([SIGNS.get(c, 0) if sign_rules else 0 for c in columns], dtype=int)


def fit_logistic(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed=C.SEED, sign_rules: bool = True):
    """Logistic regression with the regularisation strength C chosen by an
    inner 5-fold cross-validation on the TRAINING rows only (nested CV).

    Small C = strong regularisation = smaller, more cautious weights.
    Inner folds are split by participant, like everything else in Tynys.
    """
    prep = Standardised().fit(X)
    Z = prep.transform(X)
    signs = signs_for(prep.columns, sign_rules)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    inner = dict(zip(unique, rng.permutation(len(unique)) % 5))
    fold = np.array([inner[g] for g in groups])
    best_c, best_auc = 1.0, -np.inf
    for c in np.logspace(-3, 2, 12):
        aucs = []
        for k in range(5):
            tr, te = fold != k, fold == k
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            m = SignedLogistic(C=c, signs=signs).fit(Z[tr], y[tr])
            aucs.append(auroc(y[te], m.decision_function(Z[te])))
        if aucs and np.mean(aucs) > best_auc:
            best_c, best_auc = c, float(np.mean(aucs))
    model = SignedLogistic(C=best_c, signs=signs).fit(Z, y)
    model.chosen_C = best_c
    return prep, model


def cross_validated_scores(table: pd.DataFrame, columns: list[str], sign_rules: bool = True) -> np.ndarray:
    """Out-of-fold logits, reusing the participant folds from train_tb.py."""
    scores = np.full(len(table), np.nan)
    for k in sorted(table["fold"].unique()):
        train, test = table["fold"] != k, table["fold"] == k
        prep, model = fit_logistic(table.loc[train, columns], table.loc[train, "label"].to_numpy(),
                                   table.loc[train, "participant_id"].to_numpy(), sign_rules=sign_rules)
        scores[test.to_numpy()] = model.decision_function(prep.transform(table.loc[test, columns]))
    return scores


def questions_vs_tb(table: pd.DataFrame, features: list[str]) -> dict:
    """For each yes/no question: how many people answered yes / no, how many of
    them had TB, and Fisher's exact test (could the difference be chance?).
    One row per person. Only counts are written, never a person's answers."""
    people = table.drop_duplicates("participant_id")
    out = {}
    for f in features:
        x = people[[f, "label"]].dropna()
        if not set(x[f].unique()) <= {0.0, 1.0}:
            continue                                     # not a yes/no question
        yes, no = x[x[f] == 1], x[x[f] == 0]
        a, b = int(yes.label.sum()), int(len(yes) - yes.label.sum())
        c, d = int(no.label.sum()), int(len(no) - no.label.sum())
        out[f] = {"n_yes": len(yes), "tb_yes": a, "n_no": len(no), "tb_no": c,
                  "tb_rate_yes": a / len(yes) if len(yes) else None,
                  "tb_rate_no": c / len(no) if len(no) else None,
                  "fisher_p": float(fisher_exact([[a, b], [c, d]])[1]),
                  "not_answered": int(people[f].isna().sum())}
    return out


def export_model(prep: Standardised, model, threshold: float, high_threshold: float, path: Path,
                 extra: dict) -> dict:
    """Write the fitted regression as JSON for the phone app (no ML library needed there)."""
    spec = {
        "features": prep.columns,
        "median": {c: float(prep.median[c]) for c in prep.columns},
        "mean": {c: float(prep.mean[c]) for c in prep.columns},
        "std": {c: float(prep.std[c]) for c in prep.columns},
        "coef": {c: float(w) for c, w in zip(prep.columns, model.coef_[0])},
        "intercept": float(model.intercept_[0]),
        "threshold_logit": float(threshold),          # refer for testing at/above this
        "high_risk_logit": float(high_threshold),     # "high risk" at/above this
        "regularisation_C": float(getattr(model, "chosen_C", 1.0)),
        # +1 = this weight was only allowed to be >= 0, -1 = <= 0, 0 = free
        "sign_rules": {c: int(sg) for c, sg in zip(prep.columns, getattr(model, "signs", [0] * len(prep.columns)))},
        **extra,
    }
    path.write_text(json.dumps(spec, indent=2))
    return spec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True, help="oof_sessions.csv from train_tb.py (CV mode)")
    ap.add_argument("--clinical", required=True, help="clinical.csv (one row per participant)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-sign-rules", action="store_true",
                    help="fit the weights without the SIGNS limits (only for the comparison)")
    args = ap.parse_args(argv)
    sign_rules = not args.no_sign_rules
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sessions = pd.read_csv(args.sessions, dtype={"participant_id": str})
    clinical = pd.read_csv(args.clinical, dtype={"participant_id": str})
    features = available_features(clinical)
    table = sessions.merge(clinical[["participant_id"] + features], on="participant_id", how="left")
    print(f"{len(table)} sessions, questions used: {features}, sign rules: {'on' if sign_rules else 'OFF'}")
    (out / "questions_vs_tb.json").write_text(json.dumps(questions_vs_tb(table, features), indent=2))

    variants = {
        "audio_only": ["audio_score"],
        "clinical_only": features,
        "fusion": features + ["audio_score"],
    }
    report, oof = {}, table[["session_id", "participant_id", "device", "label", "fold"]].copy()
    for name, cols in variants.items():
        oof[name] = cross_validated_scores(table, cols, sign_rules)
        report[name] = {"by_device": {}}
        for dev, part in oof.groupby("device"):
            report[name]["by_device"][str(dev)] = summarize(part.label, part[name], name=f"{name}:{dev}")
    oof.to_csv(out / "oof_fusion.csv", index=False)
    (out / "fusion_metrics.json").write_text(json.dumps(report, indent=2, default=str))

    # Final models on all sessions; thresholds from the honest out-of-fold scores.
    y_all = table["label"].to_numpy()
    for name in ("audio_only", "fusion"):
        cols = variants[name]
        prep, model = fit_logistic(table[cols], y_all, table["participant_id"].to_numpy(), sign_rules=sign_rules)
        t90 = threshold_for_sensitivity(y_all, oof[name], C.WHO_TPP_MIN_SENSITIVITY)
        # "high risk" = the threshold where 90% of people WITHOUT TB score lower
        neg = np.sort(oof.loc[oof.label == 0, name].to_numpy())
        t_high = float(neg[int(0.9 * (len(neg) - 1))])
        se, sp = sens_spec(y_all, oof[name], t90)
        export_model(prep, model, t90, max(t_high, t90), out / f"{name}_model.json",
                     {"oof_sensitivity": se, "oof_specificity": sp, "n_sessions": int(len(table))})
        print(f"{name} weights: " + ", ".join(f"{c} {w:+.3f}" for c, w in zip(cols, model.coef_[0])))
    print(json.dumps({k: {d: round(v["auroc"], 3) for d, v in r["by_device"].items()}
                      for k, r in report.items()}, indent=2))


if __name__ == "__main__":
    main()
