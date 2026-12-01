"""
SYNTHETIC test data - for checking that the code runs, NOT for any result.

The real datasets are large and cannot be stored in the repository, so the
automatic tests (and anyone who wants to try the pipeline in 2 minutes) use
artificial sounds made here:
  * "cough": a noise burst with a sharp attack and an exponential decay,
    shaped by a resonance, followed by a quieter voiced tail;
  * "not a cough": a steady tone with harmonics (like a vowel), or a click.
For a synthetic "TB" label we shift the resonance a little, so a model has
something learnable. Any accuracy measured on this data means NOTHING about
tuberculosis; the generated folders are named "synthetic_*" so they can never
be confused with real data.

Usage:  python -m tynys.adapters.synthetic --out data/clips/synthetic_tb --kind tb
        python -m tynys.adapters.synthetic --out data/clips/synthetic_detector --kind detector
        python -m tynys.adapters.synthetic --out app/samples/sample.wav --kind demo-wav
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .. import config as C
from ..audio import resample, write_wav
from ..data import save_clips
from ..segment import extract_clips


def resonate(x, freq, rng, q=0.97):
    """Simple 2-pole resonator: emphasises one frequency, like a throat/airway."""
    w = 2 * np.pi * freq / C.SAMPLE_RATE
    a1, a2 = -2 * q * np.cos(w), q * q
    y = np.zeros_like(x)
    for n in range(len(x)):
        y[n] = x[n] - a1 * (y[n - 1] if n > 0 else 0) - a2 * (y[n - 2] if n > 1 else 0)
    return y / (np.max(np.abs(y)) + 1e-9)


def synthetic_cough(rng, shift_hz=0.0) -> np.ndarray:
    n = int(0.35 * C.SAMPLE_RATE)
    t = np.arange(n) / C.SAMPLE_RATE
    burst = rng.standard_normal(n) * np.exp(-t / rng.uniform(0.04, 0.09))
    burst = resonate(burst, rng.uniform(500, 900) + shift_hz, rng)
    tail_f0 = rng.uniform(120, 220)
    tail = 0.25 * np.sin(2 * np.pi * tail_f0 * t) * np.exp(-((t - 0.15) / 0.08) ** 2)
    return (burst + tail) * rng.uniform(0.2, 0.7)


def synthetic_other(rng) -> np.ndarray:
    n = int(rng.uniform(0.2, 0.6) * C.SAMPLE_RATE)
    t = np.arange(n) / C.SAMPLE_RATE
    if rng.random() < 0.5:                                   # vowel-like tone
        f0 = rng.uniform(100, 250)
        x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
        x *= np.hanning(n)
    else:                                                    # click / knock
        x = np.zeros(n)
        x[:200] = rng.standard_normal(200) * np.exp(-np.arange(200) / 30)
    return x * rng.uniform(0.2, 0.7) / (np.max(np.abs(x)) + 1e-9)


def recording(rng, sounds, seconds=6.0) -> np.ndarray:
    """Place several sounds into a background of quiet noise."""
    x = rng.standard_normal(int(seconds * C.SAMPLE_RATE)) * 0.002
    pos = int(0.3 * C.SAMPLE_RATE)
    for s in sounds:
        end = min(len(x), pos + len(s))
        x[pos:end] += s[: end - pos]
        pos = end + int(rng.uniform(0.35, 0.8) * C.SAMPLE_RATE)
        if pos >= len(x) - C.SAMPLE_RATE // 2:
            break
    return x.astype(np.float32)


def make_tb(n_people, rng):
    clips, rows, clinical = [], [], []
    for i in range(n_people):
        label = int(rng.random() < 0.3)
        pid = f"syn{i:04d}"
        for device in ("Phone A", "Phone B"):
            sounds = [synthetic_cough(rng, shift_hz=150.0 * label) for _ in range(5)]
            _, c, _ = extract_clips(recording(rng, sounds))
            for clip in c:
                clips.append(clip)
                rows.append({"participant_id": pid, "session_id": f"{pid}|{device}", "label": label,
                             "dataset": "synthetic", "site": "S", "device": device})
        clinical.append({"participant_id": pid, "label": label, "age": rng.integers(18, 80),
                         "sex_male": float(rng.random() < 0.5), "bmi": rng.normal(22 - 2 * label, 3),
                         "cough_weeks": rng.choice([0.5, 1.5, 3.5, 6.0]),
                         "night_sweats": float(rng.random() < 0.2 + 0.4 * label),
                         "weight_loss": float(rng.random() < 0.2 + 0.4 * label),
                         "fever": float(rng.random() < 0.3 + 0.2 * label),
                         "haemoptysis": float(rng.random() < 0.05 + 0.1 * label)})
    return np.stack(clips), pd.DataFrame(rows), pd.DataFrame(clinical)


def make_detector(n_recordings, rng):
    clips, rows = [], []
    for i in range(n_recordings):
        is_cough = i % 2 == 0
        sounds = [synthetic_cough(rng) if is_cough else synthetic_other(rng) for _ in range(4)]
        _, c, _ = extract_clips(recording(rng, sounds))
        for clip in c:
            clips.append(clip)
            rows.append({"participant_id": f"rec{i:04d}", "session_id": f"rec{i:04d}",
                         "label": int(is_cough), "source": "synthetic:" + ("cough" if is_cough else "other"),
                         "dataset": "synthetic"})
    return np.stack(clips), pd.DataFrame(rows)


def demo_recording(rng, sample_rate=48_000) -> np.ndarray:
    """A whole "phone recording": 1 s of quiet, 5 synthetic coughs and one
    vowel-like sound that the cough detector should ignore. Written at 48 kHz
    (like a phone microphone) so the resampler is exercised as well."""
    sounds = [synthetic_cough(rng) for _ in range(3)] + [synthetic_other(rng)] + \
             [synthetic_cough(rng) for _ in range(2)]
    x = rng.standard_normal(int(8.0 * C.SAMPLE_RATE)) * 0.002
    pos = int(1.2 * C.SAMPLE_RATE)
    for snd in sounds:
        end = min(len(x), pos + len(snd))
        x[pos:end] += snd[: end - pos]
        pos = end + int(rng.uniform(0.4, 0.7) * C.SAMPLE_RATE)
    return resample(x.astype(np.float32), C.SAMPLE_RATE, sample_rate)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=["tb", "detector", "demo-wav"], required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    if args.kind == "demo-wav":
        write_wav(args.out, demo_recording(rng), 48_000)
        print(f"synthetic demo recording -> {args.out}")
        return
    if args.kind == "tb":
        clips, meta, clinical = make_tb(args.n, rng)
        save_clips(args.out, clips, meta)
        clinical.to_csv(f"{args.out}/clinical.csv", index=False)
    else:
        clips, meta = make_detector(args.n, rng)
        save_clips(args.out, clips, meta)
    print(f"synthetic {args.kind}: {len(meta)} clips -> {args.out}")


if __name__ == "__main__":
    main()
