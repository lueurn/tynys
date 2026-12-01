"""
Tynys inside the CODA TB DREAM Challenge "continuous benchmarking" container.

The challenge organisers run this container on their HIDDEN test data, so a
model can be compared with the published challenge results without ever
seeing those recordings. Their rules (Synapse syn31472953, read 1 Dec 2026):
  input   /input/raw_test_data/*.wav       one 0.5 s cough per file
          /input/meta_info.csv             participant, filename, soundpredictionscore
          /input/CODA_TB_Clinical_Meta_Info_Test.csv   (sub-challenge 2 only)
  output  /output/predictions.csv          participant, probability (0..1)
          + a copy of the ONNX model(s) in /output
Only an ADULT with a certified + validated Synapse account may submit
(Synapse does not allow minors to use controlled data); see docker/coda/README.md.

    python run_model.py --input /input --output /output [--subchallenge 2]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from tynys import config as C
from tynys.audio import load_audio
from tynys.pipeline import Screener, sigmoid

MODELS = Path(__file__).resolve().parent / "models"


def clip_from_file(path: Path) -> np.ndarray:
    """CODA files are already single coughs: pad or cut to our 0.5 s at 16 kHz."""
    x = load_audio(path)
    clip = np.zeros(C.CLIP_SAMPLES, dtype=np.float32)
    clip[:min(len(x), C.CLIP_SAMPLES)] = x[:C.CLIP_SAMPLES]
    return clip


def yes_no(v) -> float:
    text = str(v).strip().lower()
    if text in ("yes", "y", "1", "1.0", "true"):
        return 1.0
    if text in ("no", "n", "0", "0.0", "false"):
        return 0.0
    return np.nan


def number(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def cough_category(days: float) -> float:
    """Reported cough duration in DAYS -> the app's 4 answers (in weeks)."""
    if np.isnan(days):
        return np.nan
    weeks = days / 7.0
    return 0.5 if weeks < 1 else 1.5 if weeks <= 2 else 3.5 if weeks <= 4 else 6.0


def clinical_answers(row: pd.Series) -> dict:
    """CODA clinical columns -> the app's questions (tynys/clinical.py FEATURES).
    !! Check the codings against the CODA data dictionary before submitting."""
    height_m = number(row.get("height")) / 100.0                 # cm -> m
    bmi = number(row.get("weight")) / (height_m * height_m) if height_m > 0 else np.nan
    sex = str(row.get("sex", "")).strip().lower()
    return {
        "age": number(row.get("age")),
        "sex_male": 1.0 if sex in ("male", "m") else 0.0 if sex in ("female", "f") else np.nan,
        "bmi": bmi if 10 < bmi < 60 else np.nan,
        "cough_weeks": cough_category(number(row.get("reportedcoughdur"))),
        "haemoptysis": yes_no(row.get("hemoptysis")),
        "fever": yes_no(row.get("fever")),
        "night_sweats": yes_no(row.get("night_sweats")),
        "weight_loss": yes_no(row.get("weight_loss")),
        "prev_tb": yes_no(row.get("tb_prior")),
        "smoker": yes_no(row.get("smoke_lweek")),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="/input")
    ap.add_argument("--output", default="/output")
    ap.add_argument("--models", default=str(MODELS))
    ap.add_argument("--subchallenge", type=int, choices=[1, 2], default=1)
    args = ap.parse_args(argv)
    inp, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    screener = Screener(args.models)
    meta = pd.read_csv(inp / "meta_info.csv")
    clinical = None
    if args.subchallenge == 2:
        clinical = pd.read_csv(inp / "CODA_TB_Clinical_Meta_Info_Test.csv").set_index("participant")

    rows = []
    for participant, files in meta.groupby("participant"):
        clips = np.stack([clip_from_file(inp / "raw_test_data" / Path(f).name) for f in files["filename"]])
        detector = screener.logits(screener.detector, clips)
        keep = detector > screener.cfg["detector"]["threshold_logit"]
        if keep.sum() == 0:                       # no accepted cough: use all (a prediction is required)
            keep[:] = True
        audio_score = float(np.mean(screener.logits(screener.tb, clips[keep])))
        answers = clinical_answers(clinical.loc[participant]) if clinical is not None and participant in clinical.index else None
        use_fusion = screener.answered_fraction(screener.fusion, answers) >= screener.signal["MIN_ANSWERED_FRACTION"]
        spec = screener.fusion if use_fusion else screener.audio_only
        z, _ = screener.regression(spec, {**(answers or {}), "audio_score": audio_score})
        rows.append({"participant": participant, "probability": sigmoid(z)})

    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)
    for name in ("cough_detector.onnx", "tb_cough.onnx"):
        shutil.copy(Path(args.models) / name, out / name)
    print(f"{len(rows)} participants -> {out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
