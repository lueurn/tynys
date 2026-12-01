"""
Train the COUGH DETECTOR: "is this 0.5-second sound a cough?" (yes/no).

It protects the TB model from garbage: speech, claps, a door, a sneeze or
street noise should not be analysed as a cough.

Lesson from version 0.1: that detector was trained on clean recordings made
close to the mouth, and its threshold let only 2% of non-cough sounds pass.
With a laptop half a metre away in an ordinary room (echo, a fan) it accepted
almost no real coughs, so the app kept asking to record again. Version 0.2:
  * training clips get room echo, background noise and background sounds
    (data.augment), so the network learns what a cough sounds like in a room;
  * the threshold lets 10% of non-cough sounds pass (config.DETECTOR_FALSE_ACCEPT),
    measured on validation sounds heard both clean and in a simulated room.
    A missed cough costs the health worker a repeated recording; a non-cough
    that slips through is one of at least three clips whose TB scores are
    averaged.
  * every version is checked on the same simulated rooms and noise levels
    (data.TEST_CONDITIONS), and --compare adds an older model to that check:
    its detector.pt, or the saved measurement of version 0.1
    (docs/baselines/detector_v0.1.json).

Usage:
    python -m tynys.train_detector --data data/clips/esc50 data/clips/coswara \
        --out runs/detector [--compare docs/baselines/detector_v0.1.json]
Outputs in --out: detector.pt (weights), detector_metrics.json
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from . import config as C
from .data import TEST_CONDITIONS, load_clips, participant_folds, simulate_condition
from .metrics import auroc, bootstrap_ci
from .training import load_checkpoint, predict_logits, save_checkpoint, train_net


def threshold_for_false_accept(neg_scores: np.ndarray, rate: float) -> float:
    """The logit above which only `rate` of the non-cough scores lie."""
    s = np.sort(np.asarray(neg_scores))
    return float(s[int(np.ceil((1 - rate) * len(s))) - 1])


def session_success(p: float, n: int = C.TARGET_COUGHS, k: int = C.MIN_VALID_COUGHS) -> float:
    """Chance that at least k of n coughs are accepted, if each one is accepted
    with probability p independently (binomial). The app needs 3 of 5."""
    return float(sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)))


def robustness(model, clips: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    """Detector quality on the test people in every simulated room / noise level."""
    out = {}
    for name, condition in TEST_CONDITIONS.items():
        scores = predict_logits(model, simulate_condition(clips, seed=C.SEED + 1, **condition))
        accepted = scores > threshold
        rate = float(accepted[y == 1].mean())
        out[name] = {"clip_auroc": auroc(y, scores), "cough_acceptance_rate": rate,
                     "false_accept_rate": float(accepted[y == 0].mean()),
                     "session_success": session_success(rate)}
    return out


def load_baseline(path: str | Path, clips: np.ndarray, y: np.ndarray, data: list[str], seed: int) -> dict | None:
    """The quality of an OLDER detector on the same test people and simulated rooms.

    `path` is that detector's detector.pt (measured now), or a JSON file saved
    from an earlier measurement (docs/baselines/), e.g. version 0.1, whose
    checkpoint is not published. The test people and the simulated rooms are
    fixed by the data folders and the seed, so a saved measurement is used only
    when those match this run; otherwise it is skipped with a warning.
    """
    path = Path(path)
    if path.suffix == ".json":
        saved = json.loads(path.read_text())
        same = saved.get("measured_on", {})
        if (same.get("data"), same.get("seed"), same.get("n_test_clips"), same.get("n_test_coughs")) != \
                (data, seed, int(len(y)), int(y.sum())):
            print(f"WARNING: {path} was measured on another test set ({same}); no comparison added")
            return None
        return {k: v for k, v in saved.items() if k != "measured_on"}
    old, extra = load_checkpoint(path)
    threshold = float(extra["threshold_logit"])
    return {"name": path.parent.name, "threshold_logit": threshold,
            "robustness": robustness(old, clips, y, threshold)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="clip folders (clips.npy + clips.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=C.DETECTOR_EPOCHS)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--compare", help="an older detector to check on the same test conditions: its "
                                      "detector.pt, or a saved measurement (docs/baselines/*.json)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips, meta = load_clips(*args.data)
    clips = np.asarray(clips, dtype=np.float32)
    meta["participant_id"] = meta["participant_id"].astype(str)
    labels = meta.label.to_numpy().astype(int)
    print(f"{len(meta)} clips, {int(labels.sum())} coughs, "
          f"{meta.participant_id.nunique()} recordings/people")

    # Split by recording/person into 5 folds: train on 3, choose the threshold
    # on fold 1 ("validation"), report on fold 0 ("test"), which is used for
    # nothing else, so the reported false-accept rate is honest.
    fold = meta["participant_id"].map(participant_folds(meta, 5, args.seed)).to_numpy()
    train, val, test = fold >= 2, fold == 1, fold == 0
    background = clips[train & (labels == 0)]       # training people's non-coughs only
    model, history = train_net(clips[train], meta[train].reset_index(drop=True), args.epochs,
                               val_clips=clips[val], val_labels=labels[val], seed=args.seed,
                               background=background)

    # Threshold from the validation non-coughs, heard clean AND in a room with noise.
    yv = labels[val]
    room = TEST_CONDITIONS["room_and_noise"]
    val_neg = np.concatenate([
        predict_logits(model, clips[val][yv == 0]),
        predict_logits(model, simulate_condition(clips[val][yv == 0], seed=args.seed, **room)),
    ])
    threshold = threshold_for_false_accept(val_neg, C.DETECTOR_FALSE_ACCEPT)

    scores = predict_logits(model, clips[test])
    y = labels[test]
    accepted = scores > threshold
    report = {
        "n_test_clips": int(len(y)),
        "n_test_coughs": int(y.sum()),
        "clip_auroc": auroc(y, scores),
        "clip_auroc_ci95": bootstrap_ci(y, scores, auroc),
        "threshold_logit": threshold,
        "false_accept_target": C.DETECTOR_FALSE_ACCEPT,
        "cough_acceptance_rate": float(accepted[y == 1].mean()),
        "false_accept_rate": float(accepted[y == 0].mean()),
        "false_accept_by_source": {},
        "n_by_source": {},
        "robustness": robustness(model, clips[test], y, threshold),
        "history": history,
        "data": [Path(d).name for d in args.data],      # folder names only, no personal paths
    }
    if args.compare:
        baseline = load_baseline(args.compare, clips[test], y, report["data"], args.seed)
        if baseline is not None:
            report["baseline"] = baseline
    test_meta = meta[test].reset_index(drop=True)
    if "source" in test_meta.columns:
        for src, idx in test_meta.groupby("source").groups.items():
            idx = np.asarray(list(idx))
            if (y[idx] == 0).all():
                report["false_accept_by_source"][str(src)] = float(accepted[idx].mean())
                report["n_by_source"][str(src)] = int(len(idx))
    save_checkpoint(model, out / "detector.pt",
                    {"threshold_logit": threshold, "data": [Path(d).name for d in args.data]})
    (out / "detector_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("history", "false_accept_by_source",
                                                                   "n_by_source")}, indent=2))


if __name__ == "__main__":
    main()
