"""
Datasets, augmentation and participant-level splits.

Storage format (produced by the adapters in tynys/adapters/):
    <dir>/clips.npy   float16 array (n_clips, 8000): every 0.5 s clip at 16 kHz
    <dir>/clips.csv   one row per clip, same order. Columns used:
                      participant_id, label (1 = TB / cough, 0 = no TB / not cough),
                      dataset, site, device, ...
    <dir>/clinical.csv  (TB datasets only) one row per participant

Why float16? 100 000 clips x 8000 samples take 1.6 GB instead of 3.2 GB, and
16-bit precision is the same as the original WAV files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config as C


# ---------------------------------------------------------------------------
# Loading and saving clip collections
# ---------------------------------------------------------------------------
def save_clips(out_dir: str | Path, clips: np.ndarray, meta: pd.DataFrame) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert len(clips) == len(meta), "one metadata row per clip"
    np.save(out_dir / "clips.npy", clips.astype(np.float16))
    meta.reset_index(drop=True).to_csv(out_dir / "clips.csv", index=False)


def load_clips(*dirs: str | Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Load and concatenate one or more clip collections."""
    arrays, metas = [], []
    for d in dirs:
        d = Path(d)
        arrays.append(np.load(d / "clips.npy", mmap_mode="r"))
        metas.append(pd.read_csv(d / "clips.csv", dtype={"participant_id": str}))
    clips = np.concatenate([np.asarray(a) for a in arrays]) if len(arrays) > 1 else np.asarray(arrays[0])
    meta = pd.concat(metas, ignore_index=True)
    return clips, meta


# ---------------------------------------------------------------------------
# Data augmentation: make the model robust to things that do not matter
# ---------------------------------------------------------------------------
def random_shift(x: np.ndarray, rng: np.random.Generator, max_shift=800) -> np.ndarray:
    """Move the cough up to 50 ms earlier/later (the detector is not perfect)."""
    s = int(rng.integers(-max_shift, max_shift + 1))
    if s == 0:
        return x
    y = np.zeros_like(x)
    if s > 0:
        y[s:] = x[:-s]
    else:
        y[:s] = x[-s:]
    return y


def random_microphone(x: np.ndarray, rng: np.random.Generator, max_db=6.0) -> np.ndarray:
    """Pretend the cough was recorded by another phone.

    Cheap microphones boost or cut some frequencies and lose the highest ones.
    We multiply the spectrum by a random smooth "equaliser" curve (+-6 dB) and
    a random low-pass cut-off between 3.5 and 8 kHz.
    """
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / C.SAMPLE_RATE)
    anchors_hz = np.linspace(0, C.SAMPLE_RATE / 2, 7)
    anchors_db = rng.uniform(-max_db, max_db, size=len(anchors_hz))
    gain_db = np.interp(freqs, anchors_hz, anchors_db)
    cutoff = rng.uniform(3500, 8000)
    lowpass = 1.0 / (1.0 + (freqs / cutoff) ** 8)      # smooth 8th-order roll-off
    spectrum = spectrum * (10 ** (gain_db / 20.0)) * lowpass
    return np.fft.irfft(spectrum, n=len(x)).astype(np.float32)


def random_noise(x: np.ndarray, rng: np.random.Generator, snr_db=(10, 40)) -> np.ndarray:
    """Add background noise at a random signal-to-noise ratio (10-40 dB)."""
    power = float(np.mean(x ** 2)) + 1e-12
    snr = rng.uniform(*snr_db)
    noise = rng.standard_normal(len(x)).astype(np.float32)
    # pink-ish noise (more energy at low frequencies, like a room or street)
    noise = np.cumsum(noise) * 0.02 + noise
    noise -= noise.mean()
    noise *= np.sqrt(power / (10 ** (snr / 10)) / (np.mean(noise ** 2) + 1e-12))
    return (x + noise).astype(np.float32)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = random_shift(x, rng)
    if rng.random() < 0.5:
        x = random_microphone(x, rng)
    if rng.random() < 0.5:
        x = random_noise(x, rng)
    return x


class ClipDataset(Dataset):
    """Returns (waveform tensor of 8000 samples, label tensor)."""

    def __init__(self, clips: np.ndarray, labels, train: bool, seed: int = C.SEED):
        self.clips = clips
        self.labels = np.asarray(labels, dtype=np.float32)
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = np.asarray(self.clips[i], dtype=np.float32)
        if self.train:
            x = augment(x, self.rng)
        return torch.from_numpy(x), torch.tensor([self.labels[i]])


def balanced_weights(meta: pd.DataFrame) -> np.ndarray:
    """Sampling weight for every clip so that

    * every PARTICIPANT contributes equally (someone with 40 coughs must not
      dominate someone with 4), and
    * both CLASSES contribute equally (TB-positive people are a minority).
    """
    per_person = meta.groupby("participant_id")["participant_id"].transform("count").to_numpy()
    w = 1.0 / per_person
    labels = meta["label"].to_numpy()
    for value in (0, 1):
        mask = labels == value
        if mask.any():
            w[mask] = w[mask] / w[mask].sum()
    return w / w.sum()


# ---------------------------------------------------------------------------
# Splits: ALWAYS by participant, never by clip
# ---------------------------------------------------------------------------
def participant_table(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per participant: id, label and (if present) dataset/site."""
    cols = [c for c in ("participant_id", "label", "dataset", "site") if c in meta.columns]
    return meta[cols].drop_duplicates("participant_id").reset_index(drop=True)


def participant_folds(meta: pd.DataFrame, n_splits=C.CV_FOLDS, seed=C.SEED) -> dict[str, int]:
    """Assign every participant to one of n folds, keeping the TB share similar
    in every fold (stratified). All clips of one person share the same fold, so
    the model is always tested on people it has never heard before."""
    people = participant_table(meta)
    rng = np.random.default_rng(seed)
    fold_of: dict[str, int] = {}
    for value in sorted(people["label"].unique()):
        ids = people.loc[people["label"] == value, "participant_id"].to_numpy().copy()
        rng.shuffle(ids)
        for k, pid in enumerate(ids):
            fold_of[str(pid)] = k % n_splits
    return fold_of
