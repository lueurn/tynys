"""
The complete screening of ONE patient, in Python, using exactly the files the
phone app uses (app/models/*.onnx + *.json). It is the reference the app is
tested against, and it is what runs inside the CODA benchmarking container.

    python -m tynys.pipeline recording.wav [--answers answers.json]

Steps (identical to app/js/main.js):
  1. resample to 16 kHz, check clipping;
  2. find sound events, cut 0.5 s clips;
  3. cough detector: drop everything that is not a cough;
  4. need >= 3 coughs, otherwise "record again";
  5. TB cough model on each accepted cough, average the logits -> audio score;
  6. logistic regression (questions + audio score, or audio only) -> risk;
  7. compare with the threshold chosen for >= 90% sensitivity -> decision.

`tests/test_js_parity.py` checks that app/js/screening.js gives the same answer.
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .audio import clipped_fraction, load_audio
from .segment import extract_clips


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def is_answered(v) -> bool:
    """A number (or true/false) is an answer; None, NaN and text are not.
    screening.js uses exactly the same rule."""
    if isinstance(v, bool):
        return True
    if isinstance(v, numbers.Real):
        return not math.isnan(v)
    return False


class Screener:
    def __init__(self, models_dir: str | Path = "app/models"):
        d = Path(models_dir)
        self.cfg = json.loads((d / "pipeline_config.json").read_text())
        self.signal = self.cfg["signal"]
        opts = ort.SessionOptions()
        self.detector = ort.InferenceSession(str(d / self.cfg["detector"]["file"]), opts)
        self.tb = ort.InferenceSession(str(d / self.cfg["tb_model"]["file"]), opts)
        self.fusion = json.loads((d / self.cfg["fusion"]).read_text())
        self.audio_only = json.loads((d / self.cfg["audio_only"]).read_text())

    def logits(self, session, clips: np.ndarray, batch: int = 64) -> np.ndarray:
        """One logit per clip; at most 64 clips per run (the exported batch limit)."""
        clips = np.asarray(clips, dtype=np.float32)
        parts = [session.run(None, {"audio": clips[i:i + batch]})[0][:, 0] for i in range(0, len(clips), batch)]
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    @staticmethod
    def regression(spec: dict, values: dict) -> tuple[float, list]:
        """Logistic-regression logit and each answer's contribution."""
        z = spec["intercept"]
        contributions = []
        for f in spec["features"]:
            v = values.get(f)
            v = float(v) if is_answered(v) else spec["median"][f]   # unanswered -> typical value
            part = spec["coef"][f] * (v - spec["mean"][f]) / spec["std"][f]
            z += part
            contributions.append((f, part))
        contributions.sort(key=lambda t: -abs(t[1]))
        return z, contributions

    @staticmethod
    def answered_fraction(spec: dict, answers: dict | None) -> float:
        """Share of the model's questions that have an answer (0..1)."""
        questions = [f for f in spec["features"] if f != "audio_score"]
        if not answers or not questions:
            return 0.0
        return sum(is_answered(answers.get(f)) for f in questions) / len(questions)

    def screen(self, samples: np.ndarray, answers: dict | None = None) -> dict:
        s = self.signal
        if clipped_fraction(samples) > s["MAX_CLIPPED_FRACTION"]:
            return {"status": "too_loud"}
        events, clips, noise_db = extract_clips(samples, max_clips=s["MAX_COUGHS_PER_SESSION"])
        if len(clips) == 0:
            return {"status": "no_sound", "noise_db": noise_db}

        # 1) cough detector: which sounds are real coughs?
        det = self.logits(self.detector, clips)
        accepted = det > self.cfg["detector"]["threshold_logit"]
        result = {"n_events": int(len(clips)), "n_coughs": int(accepted.sum()),
                  "onsets": [e.onset_sample for e in events],
                  "detector_logits": det.tolist(), "accepted": np.flatnonzero(accepted).tolist(),
                  "noise_db": noise_db}
        if accepted.sum() < s["MIN_VALID_COUGHS"]:
            result["status"] = "not_enough_coughs"
            return result

        # 2) TB cough model on the accepted coughs, averaged
        tb = self.logits(self.tb, clips[accepted])
        audio_score = float(np.mean(tb))

        # 3) questions + cough score -> risk
        values = dict(answers or {})
        values["audio_score"] = audio_score
        use_fusion = self.answered_fraction(self.fusion, answers) >= s["MIN_ANSWERED_FRACTION"]
        spec = self.fusion if use_fusion else self.audio_only
        z, contributions = self.regression(spec, values)
        level = "high" if z >= spec["high_risk_logit"] else ("medium" if z >= spec["threshold_logit"] else "low")
        result.update({"status": "ok", "model": "fusion" if use_fusion else "audio_only",
                       "tb_logits": tb.tolist(), "audio_score": audio_score,
                       "risk_logit": z, "risk_probability": sigmoid(z),
                       "refer": bool(z >= spec["threshold_logit"]), "level": level,
                       "threshold_logit": spec["threshold_logit"],
                       "high_risk_logit": spec["high_risk_logit"],
                       # an answer with weight 0 did not move the risk: never a reason
                       "top_reasons": [c for c in contributions if c[1] != 0][:3]})
        return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--answers", default=None, help="JSON file with the clinical answers")
    ap.add_argument("--models", default="app/models")
    args = ap.parse_args(argv)
    answers = json.loads(Path(args.answers).read_text()) if args.answers else None
    print(json.dumps(Screener(args.models).screen(load_audio(args.wav), answers), indent=2))


if __name__ == "__main__":
    main()
