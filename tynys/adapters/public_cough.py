"""
Training data for the COUGH DETECTOR from open, non-TB sound collections.

  * ESC-50 (Piczak 2015, CC BY-NC 3.0): 2,000 five-second environmental sounds
    in 50 classes. "coughing" = positive; the other 49 classes (sneezing,
    laughing, clapping, breathing, door knock, keyboard, rain, dog, ...) =
    negatives.  Download: github.com/karolpiczak/ESC-50
  * Coswara (IISc Bangalore, CC BY 4.0): per person cough-heavy, cough-shallow
    (positives) and breathing, counting, vowels (hard negatives: speech and
    breath from the SAME phones).  Download: github.com/iiscleap/Coswara-Data
  * COUGHVID (EPFL, CC BY 4.0), optional: crowdsourced coughs; we use files
    whose cough_detected score >= 0.8 as positives. Its .webm files need ffmpeg.
    Download: zenodo.org/records/4498364

Every file goes through the same event finder as the app; each event becomes
one 0.5 s clip labelled 1 (cough) or 0 (not a cough).

Usage:
    python -m tynys.adapters.public_cough esc50   --root data/raw/ESC-50-master --out data/clips/esc50 --per-class 12
    python -m tynys.adapters.public_cough coswara --root data/raw/coswara      --out data/clips/coswara
    python -m tynys.adapters.public_cough coughvid --root data/raw/coughvid    --out data/clips/coughvid

The documented detector (docs/results.json) used `--per-class 12`: all 40 ESC-50
coughs plus the first 12 files (by name) of every other class = 628 files.
`scripts/fetch_detector_data.py` downloads exactly these files.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio import load_audio
from ..data import save_clips
from ..segment import extract_clips
from .common import loudest_window

COSWARA_POSITIVE = ("cough-heavy", "cough-shallow")
COSWARA_NEGATIVE = ("breathing-deep", "breathing-shallow", "counting-normal", "counting-fast",
                    "vowel-a", "vowel-e", "vowel-o")


def clips_from_file(path: Path, max_clips: int = 6) -> np.ndarray:
    x = load_audio(path)
    _, clips, _ = extract_clips(x, max_clips=max_clips)
    if len(clips) == 0 and len(x) > 0:
        clips = loudest_window(x)[None, :]
    return clips


def add(store, clips, label, group, source):
    for c in clips:
        store["clips"].append(c)
        store["rows"].append({"participant_id": group, "session_id": group, "label": int(label),
                              "source": source, "dataset": source.split(":")[0]})


def esc50_selection(meta: pd.DataFrame, per_class: int | None = None) -> pd.DataFrame:
    """Which ESC-50 files to use.

    per_class=None -> all 2,000 files. per_class=N -> every "coughing" file plus
    the first N files (sorted by file name) of each other class. The rows keep
    the order of the metadata table, so the same files always give the same clips.
    """
    if per_class is None:
        return meta
    keep = set(meta.loc[meta["category"] == "coughing", "filename"])
    for _, group in meta[meta["category"] != "coughing"].groupby("category"):
        keep.update(group.sort_values("filename")["filename"].head(per_class))
    return meta[meta["filename"].isin(keep)]


def esc50(root: Path, store, per_class: int | None = None):
    meta = esc50_selection(pd.read_csv(root / "meta" / "esc50.csv"), per_class)
    missing = [f for f in meta["filename"] if not (root / "audio" / f).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} ESC-50 audio files are missing (first: {missing[0]}). "
                         "Download them, or add --per-class 12 if you used scripts/fetch_detector_data.py.")
    for _, r in meta.iterrows():
        label = 1 if r["category"] == "coughing" else 0
        clips = clips_from_file(root / "audio" / r["filename"])
        add(store, clips, label, f"esc50:{r['src_file']}", f"esc50:{r['category']}")


def coswara(root: Path, store, max_people: int | None):
    people = sorted({p.parent for p in root.rglob("cough-heavy.wav")})
    for k, person in enumerate(people[:max_people]):
        for name in COSWARA_POSITIVE + COSWARA_NEGATIVE:
            f = person / f"{name}.wav"
            if not f.is_file() or f.stat().st_size < 2000:
                continue
            try:
                clips = clips_from_file(f)
            except Exception as exc:          # a few Coswara files are corrupt
                print("skip", f, exc)
                continue
            add(store, clips, int(name in COSWARA_POSITIVE), f"coswara:{person.name}", f"coswara:{name}")
        if k % 200 == 0:
            print(f"coswara: {k}/{len(people)} people")


def coughvid(root: Path, store, min_score=0.8):
    meta = pd.read_csv(next(root.rglob("metadata_compiled.csv")))
    meta = meta[pd.to_numeric(meta["cough_detected"], errors="coerce") >= min_score]
    has_ffmpeg = shutil.which("ffmpeg") is not None
    # index the audio files once (searching the folder for every row would be very slow)
    files = {(p.stem, p.suffix.lower()): p for p in root.rglob("*") if p.suffix.lower() in (".wav", ".ogg", ".webm")}
    for _, r in meta.iterrows():
        for ext in (".wav", ".ogg", ".webm"):
            f = files.get((str(r["uuid"]), ext))
            if f is None:
                continue
            if ext == ".webm":
                if not has_ffmpeg:
                    break
                with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(f), tmp.name], check=True)
                    clips = clips_from_file(Path(tmp.name))
            else:
                clips = clips_from_file(f)
            add(store, clips, 1, f"coughvid:{r['uuid']}", "coughvid:cough")
            break


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["esc50", "coswara", "coughvid"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-people", type=int, default=None, help="Coswara: use only the first N people")
    ap.add_argument("--per-class", type=int, default=None,
                    help="ESC-50: all coughs + the first N files of every other class (documented run: 12)")
    args = ap.parse_args(argv)
    store = {"clips": [], "rows": []}
    root = Path(args.root)
    if args.dataset == "esc50":
        esc50(root, store, args.per_class)
    elif args.dataset == "coswara":
        coswara(root, store, args.max_people)
    else:
        coughvid(root, store)
    clips = np.stack(store["clips"]) if store["clips"] else np.zeros((0, 8000), np.float32)
    meta = pd.DataFrame(store["rows"])
    save_clips(args.out, clips, meta)
    print(f"saved {len(meta)} clips ({int(meta.label.sum()) if len(meta) else 0} coughs) to {args.out}")


if __name__ == "__main__":
    main()
