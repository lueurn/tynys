"""
Package the trained models for the phone app.

    python -m tynys.export --detector runs/detector/detector.pt \
        --tb runs/tb_final/tb_cough.pt --fusion runs/fusion --app app/models

Writes into app/models/:
    cough_detector.onnx   - raw audio -> "is it a cough?" logit
    tb_cough.onnx         - raw audio -> TB cough logit
    fusion_model.json     - logistic regression: questions + cough score -> risk
    audio_only_model.json - the same without questions (fallback)
    pipeline_config.json  - every signal-processing constant (from config.py)
Each ONNX file is checked against PyTorch before it is written ("parity test").
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from . import config as C
from .training import load_checkpoint

MODEL_VERSION = "0.2.0"


def export_onnx(checkpoint: str | Path, path: str | Path, check_clips: np.ndarray | None = None) -> dict:
    """PyTorch checkpoint -> self-contained ONNX file; returns parity statistics."""
    model, extra = load_checkpoint(checkpoint)
    model.eval()
    example = torch.zeros(2, C.CLIP_SAMPLES)
    batch = torch.export.Dim("batch", min=1, max=64)
    path = Path(path)
    tmp = path.with_suffix(".tmp.onnx")
    torch.onnx.export(model, (example,), str(tmp), input_names=["audio"], output_names=["logit"],
                      dynamic_shapes={"wave": {0: batch}}, opset_version=18)
    proto = onnx.load(str(tmp), load_external_data=True)
    onnx.save_model(proto, str(path), save_as_external_data=False)   # one file for the web
    for leftover in tmp.parent.glob(tmp.name + "*"):
        leftover.unlink()

    # Parity test: the ONNX model must give the same numbers as PyTorch.
    rng = np.random.default_rng(0)
    if check_clips is None or len(check_clips) == 0:
        check_clips = (rng.standard_normal((8, C.CLIP_SAMPLES)) * 0.05).astype(np.float32)
    check_clips = np.asarray(check_clips[:32], dtype=np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(check_clips)).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(None, {"audio": check_clips})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    assert max_diff < 1e-3, f"ONNX and PyTorch disagree by {max_diff}"
    return {"file": path.name, "bytes": path.stat().st_size, "parity_max_abs_diff": max_diff, **extra}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--tb", required=True)
    ap.add_argument("--fusion", required=True, help="folder with fusion_model.json and audio_only_model.json")
    ap.add_argument("--app", default="app/models")
    ap.add_argument("--check-clips", default=None, help="optional clip folder used for the parity test")
    ap.add_argument("--note", default="", help="free text shown in the app's About screen")
    args = ap.parse_args(argv)
    out = Path(args.app)
    out.mkdir(parents=True, exist_ok=True)

    check = None
    if args.check_clips:
        check = np.load(Path(args.check_clips) / "clips.npy", mmap_mode="r")[:32]
    det = export_onnx(args.detector, out / "cough_detector.onnx", check)
    tb = export_onnx(args.tb, out / "tb_cough.onnx", check)
    for name in ("fusion_model.json", "audio_only_model.json"):
        shutil.copy(Path(args.fusion) / name, out / name)

    pipeline = {
        "model_version": MODEL_VERSION,
        "exported_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "note": args.note,
        "signal": C.as_dict(),
        "detector": {"file": det["file"], "threshold_logit": float(det["threshold_logit"]),
                     "parity_max_abs_diff": det["parity_max_abs_diff"],
                     "trained_on": [Path(p).name for p in det.get("data", [])]},
        "tb_model": {"file": tb["file"], "parity_max_abs_diff": tb["parity_max_abs_diff"],
                     # folder names only: full paths would reveal the trainer's user name
                     "trained_on": [Path(p).name for p in tb.get("data", [])]},
        "fusion": "fusion_model.json",
        "audio_only": "audio_only_model.json",
    }
    (out / "pipeline_config.json").write_text(json.dumps(pipeline, indent=2))
    print(json.dumps(pipeline, indent=2))


if __name__ == "__main__":
    main()
