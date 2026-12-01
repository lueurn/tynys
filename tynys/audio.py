"""
Low-level audio helpers: reading files, converting to 16 kHz mono, and the
frame-energy envelope used by the cough detector.

IMPORTANT: `resample()` and `frame_energy_db()` have twins in the phone app
(app/js/dsp.js). Both implementations follow the same formulas line by line,
and tests/test_js_parity.py checks that they give the same numbers. If you
change one, change the other.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as C


def load_audio(path: str | Path, target_sr: int = C.SAMPLE_RATE) -> np.ndarray:
    """Read an audio file and return mono float32 samples at `target_sr`.

    soundfile reads WAV, FLAC and OGG. (COUGHVID's .webm files must first be
    converted with ffmpeg, see scripts/README_data.md.)
    """
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)                 # average the channels -> mono
    return resample(mono, sr, target_sr)


def resample(x: np.ndarray, sr_in: int, sr_out: int,
             half_width: int = C.RESAMPLE_HALF_WIDTH,
             rolloff: float = C.RESAMPLE_ROLLOFF) -> np.ndarray:
    """Change the sample rate with windowed-sinc (band-limited) interpolation.

    Idea: every output sample sits at a fractional position t in the input
    signal. Its value is a weighted sum of the 2*half_width nearest input
    samples; the weights come from a sinc function (the ideal low-pass
    interpolator) multiplied by a Hann window so that they fade to zero.
    When we downsample (48 kHz -> 16 kHz) the sinc is stretched so it also
    removes frequencies above the new Nyquist limit (anti-aliasing).
    """
    x = np.asarray(x, dtype=np.float64)
    if sr_in == sr_out:
        return x.astype(np.float32)
    ratio = sr_out / sr_in
    cutoff = min(1.0, ratio) * rolloff           # in units of the input Nyquist
    n_out = int(math.floor(len(x) * ratio))
    out = np.zeros(n_out, dtype=np.float64)
    W = half_width
    # Process in chunks to keep memory small for long recordings.
    chunk = 20_000
    offsets = np.arange(-W + 1, W + 1)           # 2W neighbours: floor(t)-W+1 .. floor(t)+W
    for start in range(0, n_out, chunk):
        i = np.arange(start, min(n_out, start + chunk))
        t = i / ratio                            # position in the input (fractional)
        k = np.floor(t).astype(np.int64)[:, None] + offsets[None, :]
        d = t[:, None] - k                       # distance from each neighbour
        window = np.where(np.abs(d) < W, 0.5 * (1.0 + np.cos(np.pi * d / W)), 0.0)
        weights = cutoff * np.sinc(cutoff * d) * window
        valid = (k >= 0) & (k < len(x))
        samples = np.where(valid, x[np.clip(k, 0, len(x) - 1)], 0.0)
        out[i] = (samples * weights).sum(axis=1)
    return out.astype(np.float32)


def frame_energy_db(x: np.ndarray,
                    frame: int = C.FRAME_SAMPLES,
                    hop: int = C.HOP_SAMPLES) -> np.ndarray:
    """Loudness of every 25 ms frame in decibels relative to full scale (dBFS).

    Frame i covers samples [i*hop, i*hop + frame). energy = mean(x^2),
    dB = 10*log10(energy + 1e-12). A full-scale sine is about -3 dBFS,
    a quiet room is usually below -60 dBFS.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) < frame:
        return np.zeros(0, dtype=np.float64)
    n_frames = 1 + (len(x) - frame) // hop
    # cumulative sum of squares lets us get every frame's energy in O(n)
    csum = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(n_frames) * hop
    energy = (csum[starts + frame] - csum[starts]) / frame
    return 10.0 * np.log10(energy + 1e-12)


def clipped_fraction(x: np.ndarray, level: float = C.CLIP_LEVEL) -> float:
    """Share of samples at (or beyond) the maximum level: a sign of distortion."""
    if len(x) == 0:
        return 0.0
    return float(np.mean(np.abs(x) >= level))


def write_wav(path: str | Path, x: np.ndarray, sr: int = C.SAMPLE_RATE) -> None:
    """Save float samples as 16-bit PCM WAV."""
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")
