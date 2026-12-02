"""
Collect every measured result into ONE file for the documentation.

    python -m tynys.report --runs runs --out docs

Reads (whatever exists):
  runs/detector/detector_metrics.json      cough detector, held-out test fold
  runs/tb_cv/metrics.json                  TB cough model, 5-fold CV by participant
  runs/fusion/fusion_metrics.json          cough only / questions only / both
  runs/fusion/oof_fusion.csv               out-of-fold scores (for the ROC figure)
  runs/fusion/fusion_model.json            the weights used by the app (with sign rules)
  runs/fusion/questions_vs_tb.json         TB among people who answered yes / no (counts only)
  runs/fusion_no_sign_rules/               the same fitted without sign rules (comparison)
  runs/tb_external/metrics.json            trained on Zambia, tested on TBscreen
  runs/tb_xdev_*/metrics.json              trained without one phone, tested on it
Writes docs/results.json and docs/figures/roc.svg. scripts/build_docs.mjs puts
these numbers into the PDF; anything missing is printed as "PENDING".

Honesty rule: a run on SYNTHETIC data is marked as such, and the documentation
refuses to show its numbers as results.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import roc_curve, sens_spec, summarize, threshold_for_sensitivity, triage_impact

# Categorical slots 1-3 of the documentation palette (blue, orange, aqua),
# validated for colour-blind readers; text stays in ink colours.
COLOURS = {"audio_only": "#257de0", "clinical_only": "#f47230", "fusion": "#00b894"}
NAMES = {"audio_only": "Cough only", "clinical_only": "Questions only", "fusion": "Cough + questions"}


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def is_synthetic(*texts) -> bool:
    return any("synthetic" in json.dumps(t).lower() for t in texts if t is not None)


def short(summary: dict) -> dict:
    """The few numbers the documentation needs from a metrics.summarize() dict."""
    op = summary["operating_points"]["who_min_sens90"]
    return {
        "n_participants": summary["n_participants"], "n_tb": summary["n_tb"],
        "auroc": summary["auroc"], "auroc_ci95": summary["auroc_ci95"],
        "sensitivity": op["sensitivity"], "specificity": op["specificity"],
        "specificity_ci95": op["specificity_ci95"], "meets_who_minimum": op["meets_who_minimum"],
        "impact": op["impact_at_prevalence"],
    }


def _matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Inter", "Helvetica Neue", "Helvetica", "Arial") if f in installed), "DejaVu Sans")
    plt.rcParams.update({"font.family": family, "svg.fonttype": "path"})
    return plt


def roc_figure(oof: pd.DataFrame, path: Path) -> None:
    plt = _matplotlib()

    ink, secondary, grid = "#191919", "#666666", "#e7e7e7"
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
    # WHO triage target: the top-left corner (sensitivity >= 90%, specificity >= 70%)
    ax.add_patch(plt.Rectangle((0, 0.9), 0.3, 0.12, color="#e2e2e2", zorder=0,
                               label="WHO target (sens ≥ 90%, spec ≥ 70%)"))
    ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1)
    y = oof["label"].to_numpy()
    for name in ("audio_only", "clinical_only", "fusion"):
        if name not in oof or oof[name].isna().any():
            continue
        fpr, tpr, _ = roc_curve(y, oof[name])
        ax.plot(fpr, tpr, color=COLOURS[name], lw=2, label=NAMES[name], solid_capstyle="round")
    ax.set_xlabel("1 − specificity (people without TB sent for a test)", color=ink, fontsize=8)
    ax.set_ylabel("Sensitivity (people with TB sent for a test)", color=ink, fontsize=8)
    ax.tick_params(colors=secondary, labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#c2c2c2")
    ax.grid(color=grid, lw=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=ink)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# Groups of NON-cough sounds for the detector figure (ESC-50 classes not listed
# under "body" or "nature" count as household and street sounds).
BODY = {"breathing", "sneezing", "snoring", "laughing", "crying_baby", "drinking_sipping", "brushing_teeth"}
NATURE = {"dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow", "rain",
          "sea_waves", "crackling_fire", "crickets", "chirping_birds", "wind", "thunderstorm"}


def sound_group(source: str) -> str:
    dataset, kind = source.split(":", 1)
    if dataset == "coswara":
        if kind.startswith("counting"):
            return "Speech (counting)"
        if kind.startswith("vowel"):
            return "Sustained vowels"
        return "Breathing"
    if kind == "breathing":
        return "Breathing"
    if kind in BODY:
        return "Sneeze, snore, laugh, cry"
    if kind in NATURE:
        return "Animals, rain, wind"
    return "Household and street"


def detector_figure(rates: dict, counts: dict, path: Path) -> None:
    """Horizontal bars: share of each group of NON-cough sounds accepted as a cough."""
    plt = _matplotlib()

    groups: dict[str, list[float]] = {}
    for src, rate in rates.items():
        n = counts.get(src, 0)
        g = groups.setdefault(sound_group(src), [0.0, 0])
        g[0] += rate * n
        g[1] += n
    items = sorted(((k, 100 * a / n, n) for k, (a, n) in groups.items() if n), key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(3.6, 0.32 * len(items) + 0.75), dpi=150)
    ax.barh(range(len(items)), [v for _, v, _ in items], color="#0f766e", height=0.6)
    ax.set_yticks(range(len(items)), [f"{k}  (n = {n})" for k, _, n in items], fontsize=7, color="#191919")
    ax.set_xlabel("Accepted as a cough (%)", fontsize=7.5, color="#191919")
    ax.tick_params(axis="x", labelsize=7, colors="#666666")
    ax.tick_params(axis="y", length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.grid(axis="x", color="#e7e7e7", lw=0.6)
    ax.set_axisbelow(True)
    top = max(v for _, v, _ in items)
    ax.set_xlim(0, max(3.0, top * 1.3))
    for i, (_, v, _) in enumerate(items):
        ax.text(v + 0.05, i, f"{v:.1f} %", va="center", fontsize=6.5, color="#191919")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def variant_results(oof: pd.DataFrame) -> tuple[dict, dict]:
    """Sensitivity/specificity per recording (pooled) and per person, for each variant."""
    pooled, people = {}, {}
    for variant in ("audio_only", "clinical_only", "fusion"):
        if variant not in oof or oof[variant].isna().any():
            continue
        # one recording = one decision, as in the app (one threshold for all phones)
        t = threshold_for_sensitivity(oof.label, oof[variant], 0.9)
        se, sp = sens_spec(oof.label, oof[variant], t)
        pooled[variant] = {"sensitivity": se, "specificity": sp, "n_sessions": int(len(oof)),
                           "impact": [triage_impact(se, sp, p) for p in (0.05, 0.10, 0.20)]}
        # one row per person (mean over that person's phones): honest confidence intervals
        if "participant_id" in oof:
            per = oof.groupby("participant_id").agg(label=("label", "first"), score=(variant, "mean"))
            people[variant] = short(summarize(per.label, per.score, name=variant))
    return pooled, people


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="docs")
    args = ap.parse_args(argv)
    runs, out = Path(args.runs), Path(args.out)

    detector = load(runs / "detector" / "detector_metrics.json")
    tb_cv = load(runs / "tb_cv" / "metrics.json")
    fusion = load(runs / "fusion" / "fusion_metrics.json")
    external = load(runs / "tb_external" / "metrics.json")
    oof_path = runs / "fusion" / "oof_fusion.csv"
    oof = pd.read_csv(oof_path) if oof_path.exists() else None

    results: dict = {"generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                     "synthetic": is_synthetic(detector, tb_cv, fusion, external)}
    if detector:
        results["detector"] = {k: detector[k] for k in ("n_test_clips", "n_test_coughs", "clip_auroc",
                                                        "clip_auroc_ci95", "cough_acceptance_rate",
                                                        "false_accept_rate", "false_accept_target",
                                                        "false_accept_by_source", "robustness")
                               if k in detector}
        if "baseline" in detector:          # the previous version on the same simulated rooms
            results["detector"]["baseline"] = detector["baseline"]
        if detector.get("false_accept_by_source") and detector.get("n_by_source"):
            detector_figure(detector["false_accept_by_source"], detector["n_by_source"],
                            out / "figures" / "detector.svg")
    if tb_cv and "per_participant" in tb_cv.get("cross_validation", {}):
        cv = tb_cv["cross_validation"]
        results["tb_cv"] = {"per_participant": short(cv["per_participant"]),
                            "by_device": {d: short(s) for d, s in cv["by_device"].items()}}
    if fusion:
        results["fusion"] = {variant: {d: short(s) for d, s in r["by_device"].items()}
                             for variant, r in fusion.items()}
    if oof is not None:
        pooled, people = variant_results(oof)
        results["pooled_sessions"] = pooled
        if people:
            results["variants_per_participant"] = people
        roc_figure(oof, out / "figures" / "roc.svg")
    # The weights of the questions, and the same model fitted without sign rules
    with_rules = load(runs / "fusion" / "fusion_model.json")
    without_rules = load(runs / "fusion_no_sign_rules" / "fusion_model.json")
    if with_rules:
        results["weights"] = {"with_sign_rules": with_rules["coef"],
                              "sign_rules": with_rules.get("sign_rules", {}),
                              # answers that do not move the risk at all in the app's model
                              "n_zero_with_sign_rules": sum(1 for w in with_rules["coef"].values() if w == 0)}
        if without_rules:
            results["weights"]["without_sign_rules"] = without_rules["coef"]
    answers = load(runs / "fusion" / "questions_vs_tb.json")
    if answers:
        results["questions_vs_tb"] = answers
    free_oof = runs / "fusion_no_sign_rules" / "oof_fusion.csv"
    if free_oof.exists():
        pooled, people = variant_results(pd.read_csv(free_oof))
        results["without_sign_rules"] = {"pooled_sessions": pooled, "per_participant": people}
    if external:
        ext = external.get("external", {})
        results["external"] = {d: short(s) for d, s in ext.get("by_device", {}).items()}
        if "per_participant" in ext:
            results["external"]["per_participant"] = short(ext["per_participant"])
    for xdev in sorted(runs.glob("tb_xdev_*/metrics.json")):
        m = load(xdev)["cross_validation"]
        # a hold-out run tests only on the phone it never trained on
        for device, summary in m["by_device"].items():
            results.setdefault("unseen_phone", {})[device] = short(summary)

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"results -> {out / 'results.json'}" + ("   (SYNTHETIC: not for the documentation)" if results["synthetic"] else ""))


if __name__ == "__main__":
    main()
