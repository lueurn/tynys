"""
Shared helpers for turning raw dataset recordings into 0.5 s cough clips with
EXACTLY the same steps the phone app uses (resample -> find events -> cut ->
cough detector).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import config as C
from ..audio import load_audio
from ..segment import extract_clips


class CoughFilter:
    """Optional: keep only clips that the trained cough detector accepts."""

    def __init__(self, checkpoint: str | Path | None):
        self.model = None
        self.threshold = None
        if checkpoint:
            from ..training import load_checkpoint
            self.model, extra = load_checkpoint(checkpoint)
            self.threshold = float(extra["threshold_logit"])

    def __call__(self, clips: np.ndarray) -> np.ndarray:
        """Boolean mask: True = accepted as a cough."""
        if self.model is None or len(clips) == 0:
            return np.ones(len(clips), dtype=bool)
        from ..training import predict_logits
        return predict_logits(self.model, clips) > self.threshold


def recording_to_clips(path: str | Path, cough_filter: CoughFilter | None = None,
                       max_clips: int | None = None) -> tuple[np.ndarray, dict]:
    """Load one recording and return its accepted cough clips + statistics."""
    x = load_audio(path)
    events, clips, noise_db = extract_clips(x)
    keep = cough_filter(clips) if cough_filter else np.ones(len(clips), dtype=bool)
    clips = clips[keep]
    if max_clips is not None:
        clips = clips[:max_clips]
    stats = {"seconds": len(x) / C.SAMPLE_RATE, "noise_db": noise_db,
             "events": len(events), "accepted": int(len(clips))}
    return clips, stats


def loudest_window(x: np.ndarray) -> np.ndarray:
    """Fallback when no event is found: the 0.5 s window around the loudest point."""
    centre = int(np.argmax(np.abs(x))) if len(x) else 0
    start = max(0, centre - C.CLIP_SAMPLES // 4)
    clip = np.zeros(C.CLIP_SAMPLES, dtype=np.float32)
    piece = x[start:start + C.CLIP_SAMPLES]
    clip[:len(piece)] = piece
    return clip


def yes_no(value) -> float:
    """Map yes/no/true/false/1/0 answers to 1.0/0.0 (NaN if unknown)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip().lower()
    if text in ("yes", "y", "true", "1", "1.0", "pos", "positive"):
        return 1.0
    if text in ("no", "n", "false", "0", "0.0", "neg", "negative"):
        return 0.0
    return np.nan
