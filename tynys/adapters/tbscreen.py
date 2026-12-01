"""
Adapter for the open TBscreen dataset (Nairobi, Kenya; Sharma et al.,
Science Advances 2024; code on Zenodo 10431329, CC BY 4.0).

People with pulmonary TB and people with other respiratory illness ("NTB"),
recorded with 3 devices at once: a smartphone ("pixel"), a boundary
microphone ("codec") and a condenser microphone ("yeti"). Every cough is a
separate ~1-second WAV. Raw audio exists only for participants who allowed it
(Permission_sound == "Yes").

The dataset is ONE 395 GB zip, but the raw audio is only about 2.5 GB.
scripts/fetch_tbscreen.py downloads just the tables and the audio.

Layout and coding were read from the archive itself (1 Dec 2026):
  TBscreen_Dataset/Metadata.csv                       one row per participant
  TBscreen_Dataset/Dataset_key.xlsx                   the data dictionary
  TBscreen_Dataset/Forced_coughs/Forced_coughs.csv    one row per cough file
  TBscreen_Dataset/Forced_coughs/Audio_files/<path>.wav      (1,018 files)
  TBscreen_Dataset/Passive_coughs/Passive_coughs.csv
  TBscreen_Dataset/Passive_coughs/Audio_files/<path>.wav     (27,343 files)
  Columns: subject (participant), path (file name without .wav), device,
  Label (TB / NTB), class (1 / 0), age, gndr_a (0 = male, 1 = female),
  cough_drtn (weeks), cough_bld, fever, nght_swts, un_wght_loss
  (999 = unknown), prev_tb (0 / 1 / 2 times), smkr_a (1 current, 2 former, 0 never).

"Forced" coughs are coughs on request, like in the Tynys app; "passive" coughs
happened naturally during hours of recording. We use TBscreen as an EXTERNAL
test set: other country, other microphones, other people.

Usage:
    python -m tynys.adapters.tbscreen --root data/raw/tbscreen --inspect
    python -m tynys.adapters.tbscreen --root data/raw/tbscreen --out data/clips/tbscreen_forced --types Forced
    python -m tynys.adapters.tbscreen --root data/raw/tbscreen --out data/clips/tbscreen_passive --types Passive
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio import load_audio
from ..data import save_clips
from ..segment import cut_clip, find_events
from .common import loudest_window

# Column names in the TBscreen tables, with a few alternatives in case a
# future version of the dataset renames them.
CANDIDATES = {
    "participant": ["subject", "subject_id", "participant_id", "pid"],
    "label": ["class", "Label", "tb_status", "label"],
    "file": ["path", "file_path", "filename", "file"],
    "device": ["device", "microphone", "mic"],
    "permission": ["Permission_sound", "permission"],
}


def normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def pick(df: pd.DataFrame, key: str, required=True):
    """Find the column for `key` among the candidate spellings."""
    lookup = {normalise(c): c for c in df.columns}
    for cand in CANDIDATES[key]:
        if normalise(cand) in lookup:
            return lookup[normalise(cand)]
    if required:
        raise SystemExit(f"Could not find a '{key}' column. Columns are: {list(df.columns)}\n"
                         f"Add the right name to CANDIDATES['{key}'] in {__file__}")
    return None


def parse_label(value) -> float:
    """1 / TB -> 1.0;  0 / NTB (other illness) -> 0.0;  anything else -> NaN."""
    text = str(value).strip().lower()
    if text in ("1", "1.0", "tb", "tb+", "positive"):
        return 1.0
    if text in ("0", "0.0", "ntb", "non-tb", "nontb", "control", "negative"):
        return 0.0
    return np.nan


def guess_device(path: str) -> str:
    """Device from the file name: PID_1A_1_pixel_0 -> pixel."""
    p = path.lower()
    for key in ("pixel", "codec", "yeti"):
        if key in p:
            return key
    return "unknown"


def coded(series: pd.Series, unknown=(999,)) -> np.ndarray:
    """Numeric answer column; the 'unknown' code becomes NaN."""
    v = pd.to_numeric(series, errors="coerce")
    return v.where(~v.isin(unknown)).to_numpy(dtype=float)


def cough_weeks_category(weeks) -> np.ndarray:
    """Exact weeks -> the same 4 answers the app offers (0.5 / 1.5 / 3.5 / 6.0)."""
    w = pd.to_numeric(pd.Series(weeks), errors="coerce").to_numpy(dtype=float)
    out = np.full(len(w), np.nan)
    out[w < 1] = 0.5
    out[(w >= 1) & (w <= 2)] = 1.5
    out[(w > 2) & (w <= 4)] = 3.5
    out[w > 4] = 6.0
    return out


def clinical_table(meta: pd.DataFrame) -> pd.DataFrame:
    """Metadata.csv (one row per person) -> the app's questions (clinical.FEATURES)."""
    people = meta.drop_duplicates(pick(meta, "participant"))
    out = pd.DataFrame({"participant_id": people[pick(meta, "participant")].astype(str).to_numpy()})
    out["age"] = coded(people["age"])
    out["sex_male"] = 1.0 - coded(people["gndr_a"])                  # 0 = male, 1 = female
    out["bmi"] = np.nan                                              # not recorded
    out["cough_weeks"] = cough_weeks_category(people["cough_drtn"])
    out["haemoptysis"] = coded(people["cough_bld"])
    out["fever"] = coded(people["fever"])
    out["night_sweats"] = coded(people["nght_swts"])
    out["weight_loss"] = coded(people["un_wght_loss"])
    out["chest_pain"] = np.nan                                       # not recorded
    out["short_breath"] = np.nan                                     # not recorded
    prev = coded(people["prev_tb"])
    out["prev_tb"] = np.where(np.isnan(prev), np.nan, (prev > 0).astype(float))
    smoke = coded(people["smkr_a"])
    out["smoker"] = np.where(np.isnan(smoke), np.nan, (smoke == 1).astype(float))   # current smokers
    out["label"] = people[pick(meta, "label")].map(parse_label).to_numpy()
    out["site"] = "Nairobi"
    return out


def one_clip(path: Path) -> np.ndarray:
    """A TBscreen file holds one cough: cut our 0.5 s window at its onset."""
    x = load_audio(path)
    events, _ = find_events(x)
    return cut_clip(x, events[0].onset_sample) if events else loudest_window(x)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder used by scripts/fetch_tbscreen.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--inspect", action="store_true", help="print the tables' columns and stop")
    ap.add_argument("--types", nargs="*", default=["Forced"], help="Forced and/or Passive")
    ap.add_argument("--max-per-session", type=int, default=50,
                    help="at most this many coughs per person and device (0 = all)")
    args = ap.parse_args(argv)
    root = Path(args.root)

    csvs = sorted(root.rglob("*.csv"))
    if args.inspect or not args.out:
        for c in csvs:
            df = pd.read_csv(c, nrows=3)
            print(f"\n== {c.relative_to(root)}  columns: {list(df.columns)}\n{df.head(3).to_string()}")
        return

    rows, all_clips = [], []
    skipped = {"no_permission": 0, "no_label": 0, "no_audio": 0, "over_limit": 0}
    for cough_type in args.types:
        table = next((c for c in csvs if c.name.lower() == f"{cough_type.lower()}_coughs.csv"), None)
        if table is None:
            raise SystemExit(f"{cough_type}_coughs.csv not found under {root}: run scripts/fetch_tbscreen.py")
        df = pd.read_csv(table)
        pid_col, label_col, file_col = pick(df, "participant"), pick(df, "label"), pick(df, "file")
        dev_col, perm_col = pick(df, "device", required=False), pick(df, "permission", required=False)
        audio_dir = table.parent / "Audio_files"
        per_session: dict[str, int] = {}
        for _, r in df.iterrows():
            if perm_col and str(r[perm_col]).strip().lower() != "yes":
                skipped["no_permission"] += 1
                continue
            label = parse_label(r[label_col])
            if np.isnan(label):
                skipped["no_label"] += 1
                continue
            name = str(r[file_col])
            wav = audio_dir / (name if name.lower().endswith(".wav") else f"{name}.wav")
            if not wav.is_file():
                skipped["no_audio"] += 1
                continue
            pid = str(r[pid_col])
            device = str(r[dev_col]) if dev_col else guess_device(name)
            session = f"{pid}|{device}|{cough_type}"
            if args.max_per_session and per_session.get(session, 0) >= args.max_per_session:
                skipped["over_limit"] += 1
                continue
            per_session[session] = per_session.get(session, 0) + 1
            all_clips.append(one_clip(wav))
            rows.append({"participant_id": pid, "session_id": session, "label": int(label),
                         "dataset": "tbscreen", "site": "Nairobi", "device": device,
                         "cough_type": cough_type, "source_file": str(wav.relative_to(root))})
            if len(rows) % 1000 == 0:
                print(f"{len(rows)} clips ...")
        print(f"{table.name}: {len(rows)} clips so far")

    clips = np.stack(all_clips) if all_clips else np.zeros((0, 8000), np.float32)
    save_clips(args.out, clips, pd.DataFrame(rows))
    metadata = next((c for c in csvs if c.name.lower() == "metadata.csv"), None)
    if metadata is not None:
        clinical_table(pd.read_csv(metadata)).to_csv(Path(args.out) / "clinical.csv", index=False)
    report = {"clips": len(rows), "people": len({r["participant_id"] for r in rows}), **skipped}
    (Path(args.out) / "prepare_report.json").write_text(json.dumps(report, indent=2))
    print("done:", report)


if __name__ == "__main__":
    main()
