"""docker/coda/run_model.py on a small fake CODA input folder (no Docker needed)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from tynys.adapters.synthetic import synthetic_cough
from tynys.audio import resample

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_model", ROOT / "docker/coda/run_model.py")
run_model = importlib.util.module_from_spec(spec)
sys.modules["run_model"] = run_model
spec.loader.exec_module(run_model)


def fake_input(folder: Path):
    rng = np.random.default_rng(0)
    (folder / "raw_test_data").mkdir(parents=True)
    rows = []
    for p in ("P001", "P002"):
        for k in range(4):
            x = np.zeros(8000, np.float32)
            c = synthetic_cough(rng)
            x[400:400 + len(c)] = c[:7600]
            name = f"{p}_{k}.wav"
            sf.write(folder / "raw_test_data" / name, resample(x, 16_000, 44_100), 44_100)
            rows.append({"participant": p, "filename": f"raw_test_data/{name}", "soundpredictionscore": 0.9})
    pd.DataFrame(rows).to_csv(folder / "meta_info.csv", index=False)
    pd.DataFrame([
        {"participant": "P001", "sex": "Male", "age": 40, "height": 170, "weight": 52, "reportedcoughdur": 30,
         "tb_prior": "No", "hemoptysis": "No", "weight_loss": "Yes", "smoke_lweek": "No", "fever": "Yes",
         "night_sweats": "Yes"},
        {"participant": "P002", "sex": "Female", "age": 30, "height": 160, "weight": 60, "reportedcoughdur": 5,
         "tb_prior": "No", "hemoptysis": "No", "weight_loss": "No", "smoke_lweek": "No", "fever": "No",
         "night_sweats": "No"},
    ]).to_csv(folder / "CODA_TB_Clinical_Meta_Info_Test.csv", index=False)


def test_both_subchallenges_write_valid_predictions(tmp_path):
    fake_input(tmp_path / "input")
    for sc in (1, 2):
        out = tmp_path / f"output{sc}"
        run_model.main(["--input", str(tmp_path / "input"), "--output", str(out),
                        "--models", str(ROOT / "app/models"), "--subchallenge", str(sc)])
        pred = pd.read_csv(out / "predictions.csv")
        assert list(pred.columns) == ["participant", "probability"]
        assert set(pred.participant) == {"P001", "P002"}
        assert pred.probability.between(0, 1).all()
        assert (out / "tb_cough.onnx").exists()


def test_clinical_mapping():
    a = run_model.clinical_answers(pd.Series({"sex": "Male", "age": 40, "height": 170, "weight": 52,
                                              "reportedcoughdur": 30, "hemoptysis": "No", "fever": "Yes"}))
    assert a["sex_male"] == 1.0 and abs(a["bmi"] - 52 / 1.7 ** 2) < 1e-9
    assert a["cough_weeks"] == 6.0                     # 30 days = over 4 weeks
    assert a["haemoptysis"] == 0.0 and a["fever"] == 1.0
    assert np.isnan(a["night_sweats"])
