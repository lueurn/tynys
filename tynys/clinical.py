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

Usage (after train_tb.py produced out-of-fold cough scores):
    python -m tynys.clinical --sessions runs/tb_cv/oof_sessions.csv \
        --clinical data/clips/zambia/clinical.csv --out runs/fusion
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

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


def fit_logistic(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed=C.SEED):
    """Logistic regression with the regularisation strength C chosen by an
    inner 5-fold cross-validation on the TRAINING rows only (nested CV).

    Small C = strong regularisation = smaller, more cautious weights.
    Inner folds are split by participant, like everything else in Tynys.
    """
    prep = Standardised().fit(X)
    Z = prep.transform(X)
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
            m = LogisticRegression(C=c, max_iter=2000).fit(Z[tr], y[tr])
            aucs.append(auroc(y[te], m.decision_function(Z[te])))
        if aucs and np.mean(aucs) > best_auc:
            best_c, best_auc = c, float(np.mean(aucs))
    model = LogisticRegression(C=best_c, max_iter=2000).fit(Z, y)
    model.chosen_C = best_c
    return prep, model


def cross_validated_scores(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Out-of-fold logits, reusing the participant folds from train_tb.py."""
    scores = np.full(len(table), np.nan)
    for k in sorted(table["fold"].unique()):
        train, test = table["fold"] != k, table["fold"] == k
        prep, model = fit_logistic(table.loc[train, columns], table.loc[train, "label"].to_numpy(),
                                   table.loc[train, "participant_id"].to_numpy())
        scores[test.to_numpy()] = model.decision_function(prep.transform(table.loc[test, columns]))
    return scores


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
        **extra,
    }
    path.write_text(json.dumps(spec, indent=2))
    return spec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True, help="oof_sessions.csv from train_tb.py (CV mode)")
    ap.add_argument("--clinical", required=True, help="clinical.csv (one row per participant)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sessions = pd.read_csv(args.sessions, dtype={"participant_id": str})
    clinical = pd.read_csv(args.clinical, dtype={"participant_id": str})
    features = available_features(clinical)
    table = sessions.merge(clinical[["participant_id"] + features], on="participant_id", how="left")
    print(f"{len(table)} sessions, questions used: {features}")

    variants = {
        "audio_only": ["audio_score"],
        "clinical_only": features,
        "fusion": features + ["audio_score"],
    }
    report, oof = {}, table[["session_id", "participant_id", "device", "label", "fold"]].copy()
    for name, cols in variants.items():
        oof[name] = cross_validated_scores(table, cols)
        report[name] = {"by_device": {}}
        for dev, part in oof.groupby("device"):
            report[name]["by_device"][str(dev)] = summarize(part.label, part[name], name=f"{name}:{dev}")
    oof.to_csv(out / "oof_fusion.csv", index=False)
    (out / "fusion_metrics.json").write_text(json.dumps(report, indent=2, default=str))

    # Final models on all sessions; thresholds from the honest out-of-fold scores.
    y_all = table["label"].to_numpy()
    for name in ("audio_only", "fusion"):
        cols = variants[name]
        prep, model = fit_logistic(table[cols], y_all, table["participant_id"].to_numpy())
        t90 = threshold_for_sensitivity(y_all, oof[name], C.WHO_TPP_MIN_SENSITIVITY)
        # "high risk" = the threshold where 90% of people WITHOUT TB score lower
        neg = np.sort(oof.loc[oof.label == 0, name].to_numpy())
        t_high = float(neg[int(0.9 * (len(neg) - 1))])
        se, sp = sens_spec(y_all, oof[name], t90)
        export_model(prep, model, t90, max(t_high, t90), out / f"{name}_model.json",
                     {"oof_sensitivity": se, "oof_specificity": sp, "n_sessions": int(len(table))})
    print(json.dumps({k: {d: round(v["auroc"], 3) for d, v in r["by_device"].items()}
                      for k, r in report.items()}, indent=2))


if __name__ == "__main__":
    main()
