import numpy as np
import pandas as pd

import soundfile as sf

from tynys.adapters.common import yes_no
from tynys.adapters.tbscreen import clinical_table as tbscreen_clinical
from tynys.adapters.tbscreen import guess_device, pick
from tynys.adapters.tbscreen import main as tbscreen_main
from tynys.adapters.tbscreen import parse_label as tbscreen_label
from tynys.data import load_clips
from tynys.adapters.zambia import barcode_from_filename, clinical_table, parse_folder, parse_label


def test_zambia_barcode_from_real_file_names(tmp_path):
    # file names as they are on Kaggle (December 2026)
    cases = {
        "02-399-0778.wav": "02-399-0778",
        "03-399-0324 (2).WAV": "03-399-0324",
        "02-399-0705(1).WAV": "02-399-0705",
        "02-399-0778wav (1)": "02-399-0778",
        "02-399-0758": "02-399-0758",
        "01-399-0962av": "01-399-0962",
        "01-399-0960.wav.wav": "01-399-0960",
        "01-399-0806 .wav": "01-399-0806",
        "02_399_0742.wav": "02-399-0742",
        "02-399 - 0695.wav": "02-399-0695",
        "3-399-0326.wav": "03-399-0326",
        "1663841310.wav": None,
        "02-01051.wav": None,
        "._02-399-0778.wav": None,
    }
    for name, barcode in cases.items():
        assert barcode_from_filename(name) == barcode, name
    # soundfile reads a WAV without the .wav extension (it looks at the header)
    path = tmp_path / "02-399-0758"
    sf.write(path, np.zeros(1600, dtype="float32"), 16000, format="WAV")
    assert len(sf.read(str(path))[0]) == 1600


def test_zambia_folder_names():
    assert parse_folder("Chawama Phone A") == ("Chawama", "Phone A")
    assert parse_folder("Audio-Recorder-Kanyama") == ("Kanyama", "Recorder")
    assert parse_folder("Metadata and Codebook") is None


def test_zambia_labels():
    assert parse_label("TB") == 1.0 and parse_label("No TB") == 0.0
    assert np.isnan(parse_label("pending"))


def test_zambia_answers_become_the_app_questions():
    meta = pd.DataFrame({
        "barcode": ["03-1 ", "03-2", "03-3"],
        "age": [34, "x", 61],
        "sex": ["M", "F", None],
        "bmi": [np.nan, 75.0, 18.5],
        "body_wt": [60.0, 70.0, 50.0],
        "meters_height": [1.70, 1.60, 1.64],
        "coughdur": ["3-4wks", "<1wk", "weird"],
        "haemoptysis": ["Yes", "No", None],
        "fever": ["yes", "no", "yes"],
        "ngtsweats": ["No", "Yes", "No"],
        "weightloss": ["Yes", "Yes", "No"],
        "prev_tb": ["No", "No", "Yes"],
        "tobacco_use": ["current", "never", None],
        "ground_truth_tb": ["TB", "No TB", "TB"],
        "facility_code": ["A", "B", "C"],
    })
    c = clinical_table(meta)
    assert list(c.participant_id) == ["03-1", "03-2", "03-3"]
    assert c.loc[0, "bmi"] == 60.0 / 1.70 ** 2           # recomputed from weight and height
    assert np.isnan(c.loc[1, "bmi"])                     # 75 is impossible -> dropped
    assert list(c.cough_weeks[:2]) == [3.5, 0.5] and np.isnan(c.cough_weeks[2])
    assert c.loc[0, "sex_male"] == 1.0 and c.loc[1, "sex_male"] == 0.0 and np.isnan(c.loc[2, "sex_male"])
    assert c.loc[0, "smoker"] == 1.0 and c.loc[1, "smoker"] == 0.0 and np.isnan(c.loc[2, "smoker"])
    assert list(c.night_sweats) == [0.0, 1.0, 0.0]
    assert list(c.label) == [1.0, 0.0, 1.0]
    assert np.isnan(c.loc[1, "age"])


def test_tbscreen_column_finder_and_devices():
    df = pd.DataFrame(columns=["S.NO", "path", "subject", "device", "Label", "class", "Permission_sound"])
    assert pick(df, "participant") == "subject"
    assert pick(df, "label") == "class"
    assert pick(df, "file") == "path"
    assert guess_device("PID_1A_1_pixel_0") == "pixel"
    assert guess_device("PID_175A0_yeti") == "yeti"
    assert tbscreen_label("NTB") == 0.0 and tbscreen_label("TB") == 1.0 and tbscreen_label(1) == 1.0


def test_tbscreen_coding_follows_the_data_dictionary():
    meta = pd.DataFrame({
        "subject": ["PID_1A", "PID_2C", "PID_3A"], "Label": ["TB", "NTB", "TB"], "class": [1, 0, 1],
        "age": [25, 35, 40], "gndr_a": [0, 1, 0], "cough_drtn": [0.5, 2, 12], "cough_bld": [1, 0, 0],
        "fever": [1, 0, 1], "nght_swts": [1, 999, 0], "un_wght_loss": [1, 0, 999],
        "prev_tb": [0, 2, 1], "smkr_a": [1, 2, 0],
    })
    c = tbscreen_clinical(meta)
    assert list(c.sex_male) == [1.0, 0.0, 1.0]                 # gndr_a: 0 = male, 1 = female
    assert list(c.cough_weeks) == [0.5, 1.5, 6.0]               # same answers as the app
    assert np.isnan(c.night_sweats[1]) and np.isnan(c.weight_loss[2])   # 999 = unknown
    assert list(c.prev_tb) == [0.0, 1.0, 1.0]
    assert list(c.smoker) == [1.0, 0.0, 0.0]                    # only current smokers
    assert list(c.label) == [1.0, 0.0, 1.0]
    assert c.bmi.isna().all()


def test_tbscreen_adapter_end_to_end(tmp_path):
    root = tmp_path / "raw" / "TBscreen_Dataset"
    audio = root / "Forced_coughs" / "Audio_files"
    audio.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for k, (subject, label, permission) in enumerate([("PID_1A", "TB", "Yes"), ("PID_2C", "NTB", "Yes"),
                                                      ("PID_3A", "TB", "No")]):
        for device in ("pixel", "codec"):
            name = f"{subject}_{k}_{device}"
            rows.append({"path": name, "subject": subject, "device": device, "Label": label,
                         "class": int(label == "TB"), "Permission_sound": permission})
            if permission == "Yes":
                x = np.zeros(44_100, np.float32)
                x[8_000:14_000] = rng.standard_normal(6_000) * 0.3 * np.exp(-np.arange(6_000) / 2_000)
                sf.write(audio / f"{name}.wav", x, 44_100)
    pd.DataFrame(rows).to_csv(root / "Forced_coughs" / "Forced_coughs.csv")
    pd.DataFrame([{"subject": s, "Label": l, "class": int(l == "TB"), "age": 30, "gndr_a": 1, "cough_drtn": 3,
                   "cough_bld": 0, "fever": 1, "nght_swts": 0, "un_wght_loss": 1, "prev_tb": 0, "smkr_a": 0}
                  for s, l in [("PID_1A", "TB"), ("PID_2C", "NTB"), ("PID_3A", "TB")]]
                 ).to_csv(root / "Metadata.csv")
    out = tmp_path / "clips"
    tbscreen_main(["--root", str(tmp_path / "raw"), "--out", str(out), "--types", "Forced"])
    clips, meta = load_clips(out)
    assert clips.shape == (4, 8000)                            # PID_3A did not share audio
    assert set(meta.session_id) == {"PID_1A|pixel|Forced", "PID_1A|codec|Forced",
                                    "PID_2C|pixel|Forced", "PID_2C|codec|Forced"}
    assert pd.read_csv(out / "clinical.csv").shape[0] == 3


def test_yes_no():
    assert yes_no("Yes") == 1.0 and yes_no("n") == 0.0 and yes_no(True) == 1.0
    assert np.isnan(yes_no(None)) and np.isnan(yes_no("maybe"))
