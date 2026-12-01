"""
Train and evaluate the TB COUGH MODEL.

Every clip inherits the label of its owner (1 = microbiologically confirmed
TB, 0 = no TB). The network scores each 0.5 s cough; a RECORDING SESSION
(one person, one device) gets the average of its cough scores (mean logit).

Evaluation modes (always split by participant, never by clip):
  1) Cross-validation inside one dataset:
       python -m tynys.train_tb --data data/clips/zambia --out runs/tb_cv
  2) Cross-device: train on some devices, test on an unseen device, with
     different people in train and test (participants are still split by fold):
       python -m tynys.train_tb --data data/clips/zambia --holdout device="Phone C" --out runs/tb_phoneC
  3) Cross-dataset (external validation): train on one dataset, test on another:
       python -m tynys.train_tb --data data/clips/zambia --test data/clips/tbscreen --out runs/tb_ext
  Add --final to also train the deployment model on ALL --data clips.

Outputs: oof_sessions.csv (one row per session with its out-of-fold score),
metrics.json, and with --final: tb_cough.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import load_clips, participant_folds
from .metrics import summarize
from .training import predict_logits, save_checkpoint, train_net


def session_scores(meta: pd.DataFrame, logits: np.ndarray) -> pd.DataFrame:
    """Average the clip logits of every session -> one score per session."""
    df = meta[["session_id", "participant_id", "label", "device", "dataset", "site"]].copy()
    df["logit"] = logits
    agg = df.groupby("session_id").agg(
        participant_id=("participant_id", "first"), label=("label", "first"),
        device=("device", "first"), dataset=("dataset", "first"), site=("site", "first"),
        audio_score=("logit", "mean"), n_clips=("logit", "size")).reset_index()
    return agg


def evaluate_sessions(sessions: pd.DataFrame, name: str) -> dict:
    """Metrics per device, plus per participant (mean over that person's devices)."""
    report = {"by_device": {}}
    for dev, part in sessions.groupby("device"):
        if part.label.nunique() == 2:
            report["by_device"][str(dev)] = summarize(part.label, part.audio_score, name=f"{name}:{dev}")
    people = sessions.groupby("participant_id").agg(label=("label", "first"), score=("audio_score", "mean"))
    if people.label.nunique() == 2:
        report["per_participant"] = summarize(people.label, people.score, name=f"{name}:participants")
    return report


def parse_holdout(text: str | None):
    if not text:
        return None
    column, value = text.split("=", 1)
    return column.strip(), value.strip().strip('"').strip("'")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=None, help="external test clip folders")
    ap.add_argument("--holdout", default=None, help='e.g. device="Phone C" (cross-device test)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=C.TB_EPOCHS)
    ap.add_argument("--folds", type=int, default=C.CV_FOLDS)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--final", action="store_true", help="also train the deployment model on all data")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips, meta = load_clips(*args.data)
    for col in ("participant_id", "session_id"):
        meta[col] = meta[col].astype(str)
    print(f"training data: {len(meta)} clips, {meta.session_id.nunique()} sessions, "
          f"{meta.participant_id.nunique()} people, TB share "
          f"{meta.drop_duplicates('participant_id').label.mean():.1%}")
    results = {"config": vars(args)}
    histories = {}

    if args.test:                                    # ---- external validation
        test_clips, test_meta = load_clips(*args.test)
        for col in ("participant_id", "session_id"):
            test_meta[col] = test_meta[col].astype(str)
        model, histories["external"] = train_net(clips, meta, args.epochs, seed=args.seed)
        sessions = session_scores(test_meta, predict_logits(model, test_clips))
        sessions["fold"] = -1
        results["external"] = evaluate_sessions(sessions, "external")
    else:                                            # ---- cross-validation
        holdout = parse_holdout(args.holdout)
        fold_of = participant_folds(meta, args.folds, args.seed)
        fold = meta["participant_id"].map(fold_of).to_numpy()
        parts = []
        for k in range(args.folds):
            train_mask = fold != k
            test_mask = fold == k
            if holdout:
                col, val = holdout
                is_val = meta[col].astype(str).to_numpy() == val
                train_mask &= ~is_val
                test_mask &= is_val
            print(f"fold {k + 1}/{args.folds}: {train_mask.sum()} train clips, {test_mask.sum()} test clips")
            model, histories[f"fold{k}"] = train_net(
                clips[train_mask], meta[train_mask].reset_index(drop=True), args.epochs, seed=args.seed + k)
            test_meta = meta[test_mask].reset_index(drop=True)
            s = session_scores(test_meta, predict_logits(model, clips[test_mask]))
            s["fold"] = k
            parts.append(s)
        sessions = pd.concat(parts, ignore_index=True)
        results["cross_validation"] = evaluate_sessions(sessions, "cv")

    sessions.to_csv(out / "oof_sessions.csv", index=False)
    (out / "history.json").write_text(json.dumps(histories, indent=2))
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results, indent=2, default=str)[:3000])

    if args.final:
        print("training the final deployment model on all data ...")
        model, _ = train_net(clips, meta, args.epochs, seed=args.seed)
        save_checkpoint(model, out / "tb_cough.pt", {"data": [str(d) for d in args.data]})
        print("saved", out / "tb_cough.pt")


if __name__ == "__main__":
    main()
