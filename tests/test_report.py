"""tynys.report: collects the measured numbers for the documentation."""
import json

import numpy as np
import pandas as pd

from tynys import report
from tynys.metrics import summarize


def fake_runs(root, data_name="zambia_clips"):
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 30)
    score = y + rng.normal(0, 1, len(y))
    s = summarize(y, score, n_boot=50)
    (root / "tb_cv").mkdir(parents=True)
    (root / "tb_cv" / "metrics.json").write_text(json.dumps(
        {"config": {"data": [f"data/clips/{data_name}"]},
         "cross_validation": {"by_device": {"Phone A": s}, "per_participant": s}}, default=str))
    (root / "fusion").mkdir()
    (root / "fusion" / "fusion_metrics.json").write_text(json.dumps(
        {v: {"by_device": {"Phone A": s}} for v in ("audio_only", "clinical_only", "fusion")}, default=str))
    pd.DataFrame({"participant_id": [f"p{i // 2}" for i in range(len(y))], "label": y,
                  "audio_only": score, "clinical_only": score * 0.5,
                  "fusion": score * 2}).to_csv(root / "fusion" / "oof_fusion.csv", index=False)
    (root / "tb_xdev_phoneA").mkdir()
    (root / "tb_xdev_phoneA" / "metrics.json").write_text(json.dumps(
        {"cross_validation": {"by_device": {"Phone A": s}}}, default=str))
    (root / "detector").mkdir()
    (root / "detector" / "detector_metrics.json").write_text(json.dumps(
        {"n_test_clips": 10, "n_test_coughs": 4, "clip_auroc": 0.9, "clip_auroc_ci95": [0.8, 1.0],
         "cough_acceptance_rate": 0.8, "false_accept_rate": 0.02, "data": ["esc50", "coswara"],
         "false_accept_by_source": {"esc50:dog": 0.0, "coswara:counting-normal": 0.05},
         "n_by_source": {"esc50:dog": 8, "coswara:counting-normal": 40}}))


def test_real_runs_are_collected(tmp_path):
    fake_runs(tmp_path / "runs")
    report.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "docs")])
    r = json.loads((tmp_path / "docs" / "results.json").read_text())
    assert r["synthetic"] is False
    assert r["tb_cv"]["per_participant"]["n_participants"] == 60
    assert 0.5 < r["tb_cv"]["per_participant"]["auroc"] <= 1
    assert r["pooled_sessions"]["fusion"]["sensitivity"] >= 0.9
    assert [i["prevalence"] for i in r["pooled_sessions"]["fusion"]["impact"]] == [0.05, 0.10, 0.20]
    assert (tmp_path / "docs" / "figures" / "roc.svg").stat().st_size > 1000
    assert r["variants_per_participant"]["fusion"]["n_participants"] == 30   # 2 rows per person
    assert set(r["unseen_phone"]) == {"Phone A"}
    assert r["detector"]["false_accept_rate"] == 0.02
    assert (tmp_path / "docs" / "figures" / "detector.svg").stat().st_size > 1000


def test_the_sign_rule_comparison_is_collected(tmp_path):
    runs = tmp_path / "runs"
    fake_runs(runs)
    (runs / "fusion" / "fusion_model.json").write_text(json.dumps(
        {"coef": {"haemoptysis": 0.0, "audio_score": 0.5}, "sign_rules": {"haemoptysis": 1, "audio_score": 1}}))
    (runs / "fusion_no_sign_rules").mkdir()
    (runs / "fusion_no_sign_rules" / "fusion_model.json").write_text(json.dumps(
        {"coef": {"haemoptysis": -0.3, "audio_score": 0.5}, "sign_rules": {"haemoptysis": 0, "audio_score": 0}}))
    oof = pd.read_csv(runs / "fusion" / "oof_fusion.csv")
    oof.to_csv(runs / "fusion_no_sign_rules" / "oof_fusion.csv", index=False)
    report.main(["--runs", str(runs), "--out", str(tmp_path / "docs")])
    r = json.loads((tmp_path / "docs" / "results.json").read_text())
    assert r["weights"]["with_sign_rules"]["haemoptysis"] == 0.0
    assert r["weights"]["without_sign_rules"]["haemoptysis"] == -0.3
    assert r["weights"]["sign_rules"]["haemoptysis"] == 1
    assert r["weights"]["n_zero_with_sign_rules"] == 1
    same = r["without_sign_rules"]["per_participant"]["fusion"]
    assert same == r["variants_per_participant"]["fusion"]          # same scores -> same numbers
    assert r["without_sign_rules"]["pooled_sessions"]["fusion"]["sensitivity"] >= 0.9


def test_synthetic_runs_are_flagged(tmp_path):
    fake_runs(tmp_path / "runs", data_name="synthetic_tb")
    report.main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "docs")])
    assert json.loads((tmp_path / "docs" / "results.json").read_text())["synthetic"] is True


def test_nothing_measured_yet(tmp_path):
    report.main(["--runs", str(tmp_path / "missing"), "--out", str(tmp_path / "docs")])
    r = json.loads((tmp_path / "docs" / "results.json").read_text())
    assert set(r) == {"generated_utc", "synthetic"}
