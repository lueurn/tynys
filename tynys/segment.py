"""
Finding cough-like sound events in a recording and cutting 0.5 s clips.

This is classic signal processing, not machine learning:
  1. measure the loudness of every 25 ms frame (energy envelope, in dB);
  2. estimate the background noise level (20th percentile of all frames);
  3. frames that are 15 dB louder than the background are "active";
  4. join active frames into events, drop very short clicks;
  5. cut a 0.5 s clip starting 50 ms before each event onset.

The clips are then checked by the learned cough detector (CNN), which rejects
speech, claps, door knocks, etc. The phone app runs the identical algorithm in
app/js/dsp.js (`findEvents`).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from . import config as C
from .audio import frame_energy_db, clipped_fraction


@dataclass
class Event:
    onset_sample: int       # where the cough starts (in samples at 16 kHz)
    length_frames: int      # how long the sound stays above the threshold
    peak_db: float          # loudest frame of the event (dBFS)
    snr_db: float           # peak level minus background noise level

    def to_dict(self):
        return asdict(self)


def percentile_floor(values: np.ndarray, p: float) -> float:
    """Simple percentile: sort and take element floor(p/100 * (n-1)).

    (Written by hand instead of np.percentile so that the JavaScript twin can
    reproduce it exactly.)
    """
    s = np.sort(np.asarray(values, dtype=np.float64))
    idx = int(np.floor(p / 100.0 * (len(s) - 1)))
    return float(s[idx])


def find_events(x: np.ndarray) -> tuple[list[Event], float]:
    """Return the list of detected sound events and the noise level (dBFS)."""
    e = frame_energy_db(x)
    n = len(e)
    if n == 0:
        return [], -120.0
    noise_db = percentile_floor(e, C.NOISE_PERCENTILE)
    threshold = max(noise_db + C.ONSET_DB_ABOVE_NOISE, C.ABSOLUTE_MIN_DB)
    active = e > threshold

    # 1) runs of consecutive active frames: [start, end)
    runs = []
    i = 0
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1

    # 2) merge runs separated by a short gap (parts of the same cough)
    merged: list[list[int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] < C.MERGE_GAP_FRAMES:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    # 3) drop clicks and onsets that are too close to the previous one
    events: list[Event] = []
    last_onset = None
    for start, end in merged:
        if end - start < C.MIN_EVENT_FRAMES:
            continue
        if last_onset is not None and start - last_onset < C.MIN_ONSET_DISTANCE_FRAMES:
            continue
        peak = float(np.max(e[start:end]))
        events.append(Event(onset_sample=start * C.HOP_SAMPLES,
                            length_frames=end - start,
                            peak_db=peak,
                            snr_db=peak - noise_db))
        last_onset = start
    return events, noise_db


def cut_clip(x: np.ndarray, onset_sample: int) -> np.ndarray:
    """0.5 s window that starts PRE_ROLL before the onset (zero-padded at the end)."""
    start = max(0, onset_sample - C.PRE_ROLL_SAMPLES)
    clip = np.zeros(C.CLIP_SAMPLES, dtype=np.float32)
    piece = x[start:start + C.CLIP_SAMPLES]
    clip[:len(piece)] = piece
    return clip


def extract_clips(x: np.ndarray, max_clips: int | None = None):
    """Events + their clips, stacked as an array of shape (n, CLIP_SAMPLES)."""
    events, noise_db = find_events(x)
    if max_clips is not None:
        events = events[:max_clips]
    if not events:
        return events, np.zeros((0, C.CLIP_SAMPLES), dtype=np.float32), noise_db
    clips = np.stack([cut_clip(x, ev.onset_sample) for ev in events])
    return events, clips, noise_db


def quality_report(x: np.ndarray) -> dict:
    """Numbers that tell whether a recording is usable at all."""
    events, noise_db = find_events(x)
    clipped = clipped_fraction(x)
    return {
        "duration_s": len(x) / C.SAMPLE_RATE,
        "noise_db": noise_db,
        "clipped_fraction": clipped,
        "too_loud": clipped > C.MAX_CLIPPED_FRACTION,
        "n_events": len(events),
        "events": [ev.to_dict() for ev in events],
    }
