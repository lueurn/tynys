"""
Adapter for the open Zambia TB cough dataset:
"Google + CIDRZ Health AI Evaluation Zambia" (Kaggle: googlehealthai/google-health-ai).

What is inside (checked on the Kaggle page, 1 Dec 2026):
  * Metadata and Codebook/.../GHAI_Final_Data_2023.csv - 1,828 presumptive-TB
    adults from 3 clinics in Lusaka; columns include barcode, sex, age, bmi,
    coughdur, haemoptysis, chestpain, shortbreath, fever, ngtsweats, weightloss,
    prev_tb, tobacco_use, xpert_results, culture_results, ground_truth_tb,
    facility_code (plus chest X-ray AI scores, which we deliberately do NOT use:
    a village health post has no X-ray).
  * Audio recorded SIMULTANEOUSLY on 4 devices: "Audio-Recorder-<site>",
    "<site> Phone A" (low tier), "Phone B" (mid tier), "Phone C" (high tier).
    One WAV per participant per device, named by barcode (by hand, so some
    names are irregular: see barcode_from_filename). The page speaks of audio
    for 664 participants; the download of 1 Dec 2026 held 1,485 recordings,
    of which 1,335 belong to 364 people with a lab result.
  License: Database ODbL, contents (c) original authors -> never put the audio
  itself into our public repository; the README explains how to download it.

Usage:
    python -m tynys.adapters.zambia --root data/raw/zambia --out data/clips/zambia \
        [--detector runs/detector/detector.pt] [--devices "Phone A" "Phone B" "Phone C"]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import save_clips
from .common import CoughFilter, recording_to_clips, yes_no

COUGH_WEEKS = {"no cough": 0.0, "<1wk": 0.5, "1-2wks": 1.5, "3-4wks": 3.5, ">4weeks": 6.0}


def parse_label(value) -> float:
    """ground_truth_tb -> 1 (TB) / 0 (no TB) / NaN (unknown)."""
    text = str(value).strip().lower()
    if text in ("tb", "1", "1.0", "true", "yes", "positive", "pos"):
        return 1.0
    if text in ("no tb", "0", "0.0", "false", "no", "negative", "neg"):
        return 0.0
    return np.nan


def parse_folder(name: str) -> tuple[str, str] | None:
    """'Chawama Phone A' -> ('Chawama', 'Phone A'); 'Audio-Recorder-Kanyama' -> ('Kanyama', 'Recorder')."""
    m = re.match(r"^(.*)\s+(Phone [ABC])$", name.strip())
    if m:
        return m.group(1).replace("-", " ").strip(), m.group(2)
    m = re.match(r"^Audio-Recorder-(.*)$", name.strip())
    if m:
        return m.group(1).replace("-", " ").strip(), "Recorder"
    return None


def barcode_from_filename(name: str) -> str | None:
    """Participant barcode ("02-399-0758") from an audio file name, or None.

    The Kaggle files are named by barcode, but by hand, so the real names vary:
    "03-399-0324 (2).WAV", "02-399-0778wav (1)", "02-399-0758" (no extension),
    "01-399-0962av", "01-399-0960.wav.wav", "02_399_0742.wav", "02-399 - 0695.wav",
    "3-399-0326.wav" (leading zero missing). Names that are not a barcode at all
    (for example "1663841310.wav") give None.
    """
    if name.startswith("."):
        return None
    stem, previous = name.strip(), None
    while stem != previous:                        # extensions and "(2)" in any order
        previous = stem
        stem = re.sub(r"\s*\(\d+\)$", "", stem)
        stem = re.sub(r"\.?w?av$", "", stem, flags=re.IGNORECASE).rstrip(" .")
    m = re.fullmatch(r"(\d{1,2})\s*[-_]\s*(\d{3})\s*[-_]\s*(\d{1,4})", stem)
    if not m:
        return None
    return f"{int(m.group(1)):02d}-{m.group(2)}-{int(m.group(3)):04d}"


def clinical_table(meta: pd.DataFrame) -> pd.DataFrame:
    """Map the Zambia columns onto the app's questions (see clinical.FEATURES)."""
    out = pd.DataFrame({"participant_id": meta["barcode"].astype(str).str.strip()})
    out["age"] = pd.to_numeric(meta.get("age"), errors="coerce")
    sex = meta["sex"].astype(str).str.lower().str.strip()
    out["sex_male"] = np.where(sex.isin(["m", "male"]), 1.0, np.where(sex.isin(["f", "female"]), 0.0, np.nan))
    bmi = pd.to_numeric(meta.get("bmi"), errors="coerce")
    if "body_wt" in meta and "meters_height" in meta:   # recompute where bmi is missing
        w = pd.to_numeric(meta["body_wt"], errors="coerce")
        h = pd.to_numeric(meta["meters_height"], errors="coerce")
        bmi = bmi.fillna(w / (h * h))
    out["bmi"] = bmi.where((bmi > 10) & (bmi < 60))      # drop impossible values
    out["cough_weeks"] = meta["coughdur"].astype(str).str.strip().map(COUGH_WEEKS)
    for src, dst in (("haemoptysis", "haemoptysis"), ("fever", "fever"), ("ngtsweats", "night_sweats"),
                     ("weightloss", "weight_loss"), ("chestpain", "chest_pain"),
                     ("shortbreath", "short_breath"), ("prev_tb", "prev_tb")):
        out[dst] = meta[src].map(yes_no) if src in meta else np.nan
    tobacco = meta["tobacco_use"].astype(str).str.lower().str.strip()
    out["smoker"] = np.where(tobacco == "current", 1.0, np.where(meta["tobacco_use"].isna(), np.nan, 0.0))
    out["label"] = meta["ground_truth_tb"].map(parse_label)
    out["site"] = meta.get("facility_code", pd.Series(["?"] * len(meta))).astype(str)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with the downloaded Kaggle dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", default=None, help="detector.pt: keep only accepted coughs")
    ap.add_argument("--devices", nargs="*", default=["Phone A", "Phone B", "Phone C", "Recorder"])
    ap.add_argument("--max-clips", type=int, default=40, help="max coughs kept per recording")
    args = ap.parse_args(argv)

    root = Path(args.root)
    meta_path = next(root.rglob("GHAI_Final_Data_2023.csv"))
    meta = pd.read_csv(meta_path)
    print("ground_truth_tb values:", meta["ground_truth_tb"].value_counts(dropna=False).to_dict())
    clinical = clinical_table(meta)
    known = clinical.dropna(subset=["label"]).set_index("participant_id")

    cough_filter = CoughFilter(args.detector)
    all_clips, rows = [], []
    report = {"recordings": 0, "no_label": 0, "no_coughs": 0, "by_device": {}, "no_label_files": []}
    for folder in sorted(p for p in root.rglob("*") if p.is_dir()):
        parsed = parse_folder(folder.name)
        if not parsed or parsed[1] not in args.devices:
            continue
        if any(part.startswith(".") for part in folder.relative_to(root).parts):
            continue                                # e.g. .part/ = unfinished downloads
        site, device = parsed
        for wav in sorted(p for p in folder.iterdir() if p.is_file()):
            barcode = barcode_from_filename(wav.name)
            if barcode is None and wav.suffix.lower() != ".wav":
                continue                            # not an audio file
            report["recordings"] += 1
            if barcode not in known.index:
                report["no_label"] += 1
                report["no_label_files"].append(f"{folder.name}/{wav.name}")
                continue
            clips, stats = recording_to_clips(wav, cough_filter, args.max_clips)
            if len(clips) == 0:
                report["no_coughs"] += 1
                continue
            label = int(known.loc[barcode, "label"])
            for _ in range(len(clips)):
                rows.append({"participant_id": barcode, "session_id": f"{barcode}|{device}",
                             "label": label, "dataset": "zambia", "site": site, "device": device,
                             "source_file": f"{folder.name}/{wav.name}"})
            all_clips.append(clips)
            d = report["by_device"].setdefault(device, {"sessions": 0, "clips": 0})
            d["sessions"] += 1
            d["clips"] += int(len(clips))
        print(f"{folder.name}: done")

    clips = np.concatenate(all_clips) if all_clips else np.zeros((0, 8000), np.float32)
    save_clips(args.out, clips, pd.DataFrame(rows))
    clinical.dropna(subset=["label"]).to_csv(Path(args.out) / "clinical.csv", index=False)
    (Path(args.out) / "prepare_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
