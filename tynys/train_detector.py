"""
Train the COUGH DETECTOR: "is this 0.5-second sound a cough?" (yes/no).

It protects the TB model from garbage: speech, claps, a door, a sneeze or
street noise must never be analysed as a cough. We prefer to reject a real
cough (the health worker simply records again) over accepting a non-cough, so
the threshold is chosen for a LOW false-accept rate (2% of non-cough sounds).

Usage:
    python -m tynys.train_detector --data data/clips/esc50 data/clips/coswara \
        --out runs/detector
Outputs in --out: detector.pt (weights), detector_metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import config as C
from .data import load_clips, participant_folds
from .metrics import auroc, bootstrap_ci
from .training import predict_logits, save_checkpoint, train_net

FALSE_ACCEPT_TARGET = 0.02


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="clip folders (clips.npy + clips.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=C.DETECTOR_EPOCHS)
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips, meta = load_clips(*args.data)
    meta["participant_id"] = meta["participant_id"].astype(str)
    print(f"{len(meta)} clips, {int(meta.label.sum())} coughs, "
          f"{meta.participant_id.nunique()} recordings/people")

    # Split by recording/person into 5 folds: train on 3, choose the threshold
    # on fold 1 ("validation"), report on fold 0 ("test"), which is used for
    # nothing else, so the reported false-accept rate is honest.
    fold = meta["participant_id"].map(participant_folds(meta, 5, args.seed)).to_numpy()
    train, val, test = fold >= 2, fold == 1, fold == 0
    model, history = train_net(clips[train], meta[train].reset_index(drop=True), args.epochs,
                               val_clips=clips[val], val_labels=meta.label[val].to_numpy(),
                               seed=args.seed)

    val_scores = predict_logits(model, clips[val])
    val_neg = np.sort(val_scores[meta.label[val].to_numpy() == 0])
    # threshold: only FALSE_ACCEPT_TARGET of non-cough sounds score above it
    threshold = float(val_neg[int(np.ceil((1 - FALSE_ACCEPT_TARGET) * len(val_neg))) - 1])
    scores = predict_logits(model, clips[test])
    y = meta.label[test].to_numpy().astype(int)
    accepted = scores > threshold
    report = {
        "n_test_clips": int(len(y)),
        "n_test_coughs": int(y.sum()),
        "clip_auroc": auroc(y, scores),
        "clip_auroc_ci95": bootstrap_ci(y, scores, auroc),
        "threshold_logit": threshold,
        "cough_acceptance_rate": float(accepted[y == 1].mean()),
        "false_accept_rate": float(accepted[y == 0].mean()),
        "false_accept_by_source": {},
        "n_by_source": {},
        "history": history,
        "data": [Path(d).name for d in args.data],      # folder names only, no personal paths
    }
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
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
