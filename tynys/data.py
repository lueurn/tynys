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


def loudest_frame_power(x: np.ndarray, frame: int = C.FRAME_SAMPLES) -> float:
    """Mean power of the loudest 25 ms of the clip, i.e. of the cough burst.

    Signal-to-noise ratios are measured against this, not against the whole
    clip: a 0.5 s clip is mostly the quiet tail after the cough, so its average
    power says little about how loud the cough was.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= frame:
        return float(np.mean(x ** 2)) + 1e-12
    csum = np.concatenate([[0.0], np.cumsum(x * x)])
    return float(np.max(csum[frame:] - csum[:-frame]) / frame) + 1e-12


def coloured_noise(n: int, rng: np.random.Generator, colour: float | None = None,
                   hum: bool | None = None) -> np.ndarray:
    """Background noise with a random "colour".

    colour 0 = white noise (hiss), 1 = pink (a room, a street, a laptop fan),
    2 = brown (wind, rumble). The power at frequency f falls like 1/f**colour.
    Sometimes 50 Hz mains hum (and its harmonics 100, 150 Hz) is added.
    """
    colour = rng.uniform(0.0, 2.0) if colour is None else colour
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(1, np.arange(len(spectrum)))
    noise = np.fft.irfft(spectrum / f ** (colour / 2), n)
    noise /= np.std(noise) + 1e-12
    if hum is None:
        hum = rng.random() < C.AUG_HUM_PROB
    if hum:
        t = np.arange(n) / C.SAMPLE_RATE
        wave = sum(rng.uniform(0, 1) * np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 2 * np.pi))
                   for k in (1, 2, 3))
        noise = noise + rng.uniform(0.5, 3.0) * wave
    return noise


def add_background(x: np.ndarray, rng: np.random.Generator, snr_db: float,
                   sounds: np.ndarray | None = None, colour: float | None = None,
                   hum: bool | None = None) -> np.ndarray:
    """Add background `snr_db` decibels quieter than the cough burst.

    The background is coloured noise, or (if `sounds` is given, with
    probability AUG_SOUND_PROB) a real non-cough sound: speech in the
    corridor, a door, rain... The cough stays a cough: only the label of the
    clip itself counts.
    """
    x = np.asarray(x, dtype=np.float64)
    noise = None
    if sounds is not None and len(sounds) and rng.random() < C.AUG_SOUND_PROB:
        noise = np.asarray(sounds[rng.integers(len(sounds))], dtype=np.float64)[: len(x)]
        if len(noise) < len(x) or np.mean(noise ** 2) < 1e-10:
            noise = None                                  # silent or too short: use noise instead
    if noise is None:
        noise = coloured_noise(len(x), rng, colour, hum)
    scale = np.sqrt(loudest_frame_power(x) / 10 ** (snr_db / 10) / (np.mean(noise ** 2) + 1e-12))
    return (x + scale * noise).astype(np.float32)


def room_impulse_response(rng: np.random.Generator, rt60: float, drr_db: float) -> np.ndarray:
    """A simple synthetic room: what the microphone hears after one click.

    First the direct sound (a single 1 at time 0), then, from 3 ms on, the
    echo: random reflections that fade by 60 dB in `rt60` seconds
    (exp(-6.9) = 1/1000 = -60 dB). `drr_db` is how much louder the direct
    sound is than all the echo together: +10 dB = phone close to the mouth,
    0 dB = laptop half a metre away, -5 dB = across a big room.
    """
    n = max(1, int(C.SAMPLE_RATE * rt60 * 1.2))
    t = np.arange(n) / C.SAMPLE_RATE
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail[: int(0.003 * C.SAMPLE_RATE)] = 0.0
    h = tail / (np.sqrt(np.sum(tail ** 2)) + 1e-12) * 10 ** (-drr_db / 20)
    h[0] += 1.0
    return h


def add_reverb(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Convolve the clip with a room impulse response (via the FFT), same length."""
    x = np.asarray(x, dtype=np.float64)
    n = 1 << int(np.ceil(np.log2(len(x) + len(h) - 1)))
    y = np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(h, n), n)[: len(x)]
    return y.astype(np.float32)


def random_room(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pretend the cough was recorded in a random room (see config AUG_*)."""
    h = room_impulse_response(rng, rng.uniform(*C.AUG_RT60_SECONDS), rng.uniform(*C.AUG_DRR_DB))
    return add_reverb(x, h)


def augment(x: np.ndarray, rng: np.random.Generator, sounds: np.ndarray | None = None) -> np.ndarray:
    """Random shift, room echo, microphone colouring and background noise."""
    x = random_shift(x, rng)
    if rng.random() < C.AUG_ROOM_PROB:
        x = random_room(x, rng)
    if rng.random() < C.AUG_MIC_PROB:
        x = random_microphone(x, rng)
    if rng.random() < C.AUG_NOISE_PROB:
        x = add_background(x, rng, rng.uniform(*C.AUG_SNR_DB), sounds)
    return x


# Fixed test conditions for the robustness check (train_detector.py): the same
# simulated rooms and noise for every model, so versions can be compared.
TEST_CONDITIONS = {
    "clean": {},
    "noise_30db": {"snr_db": 30},
    "noise_20db": {"snr_db": 20},
    "noise_10db": {"snr_db": 10},
    "small_room": {"rt60": 0.4, "drr_db": 3},
    "medium_room": {"rt60": 0.6, "drr_db": 0},
    "large_room": {"rt60": 0.8, "drr_db": -3},
    "room_and_noise": {"rt60": 0.4, "drr_db": 3, "snr_db": 25},
}


def simulate_condition(clips: np.ndarray, rt60: float | None = None, drr_db: float | None = None,
                       snr_db: float | None = None, seed: int = C.SEED) -> np.ndarray:
    """Every clip as it would sound in one fixed room / noise level.

    The noise here is always pink (like a room or a laptop fan) without hum,
    and the random parts come from `seed`, so the result is reproducible.
    """
    rng = np.random.default_rng(seed)
    out = np.empty((len(clips), np.shape(clips)[1]), dtype=np.float32)
    for i, x in enumerate(clips):
        x = np.asarray(x, dtype=np.float32)
        if rt60:
            x = add_reverb(x, room_impulse_response(rng, rt60, drr_db))
        if snr_db is not None:
            x = add_background(x, rng, snr_db, colour=1.0, hum=False)
        out[i] = x
    return out


class ClipDataset(Dataset):
    """Returns (waveform tensor of 8000 samples, label tensor)."""

    def __init__(self, clips: np.ndarray, labels, train: bool, seed: int = C.SEED,
                 sounds: np.ndarray | None = None):
        self.clips = clips
        self.labels = np.asarray(labels, dtype=np.float32)
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.sounds = sounds            # optional background sounds (see add_background)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = np.asarray(self.clips[i], dtype=np.float32)
        if self.train:
            x = augment(x, self.rng, self.sounds)
        return torch.from_numpy(np.asarray(x, dtype=np.float32)), torch.tensor([self.labels[i]])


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
