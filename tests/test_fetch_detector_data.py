"""scripts/fetch_detector_data.py and the ESC-50 file selection, without the
internet: a folder on disk plays the role of the GitHub server (file:// URLs)."""
import importlib.util
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from tynys.adapters.public_cough import esc50_selection

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_detector_data", ROOT / "scripts/fetch_detector_data.py")
fetch = importlib.util.module_from_spec(spec)
sys.modules["fetch_detector_data"] = fetch
spec.loader.exec_module(fetch)


def fake_esc50_table(per_category=5):
    rows = []
    for c, category in enumerate(["coughing", "dog", "rain"]):
        for k in reversed(range(per_category)):              # deliberately not sorted
            rows.append({"filename": f"{k}-{c}-A-{c}.wav", "fold": 1, "target": c,
                         "category": category, "src_file": f"{k}{c}"})
    return pd.DataFrame(rows)


def test_esc50_selection_keeps_all_coughs_and_n_of_each_other_class():
    meta = fake_esc50_table()
    sel = esc50_selection(meta, 2)
    assert (sel.category == "coughing").sum() == 5
    assert (sel.category == "dog").sum() == 2 and (sel.category == "rain").sum() == 2
    # the first two names of each class, in the original order of the table
    assert set(sel[sel.category == "dog"].filename) == {"0-1-A-1.wav", "1-1-A-1.wav"}
    assert list(sel.index) == sorted(sel.index)
    assert esc50_selection(meta, None) is meta


def test_fetch_esc50_downloads_only_the_selected_files(tmp_path):
    server = tmp_path / "server"
    meta = fake_esc50_table()
    (server / "meta").mkdir(parents=True)
    meta.to_csv(server / "meta" / "esc50.csv", index=False)
    (server / "audio").mkdir()
    for name in meta.filename:
        sf.write(server / "audio" / name, np.zeros(800, np.float32), 16000)
    raw = tmp_path / "raw"
    n = fetch.fetch_esc50(raw, 1, base_url=server.as_uri())
    assert n == 5 + 1 + 1
    got = sorted(p.name for p in (raw / "ESC-50-master" / "audio").iterdir())
    assert got == sorted(esc50_selection(meta, 1).filename)
    # a second run finds everything in place and downloads nothing
    assert fetch.fetch_esc50(raw, 1, base_url=server.as_uri()) == 7


def split_tar_gz(folder: Path, name: str, out: Path, part_size: int) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(folder, arcname=name)
    data = buffer.getvalue()
    out.mkdir(parents=True, exist_ok=True)
    for i, suffix in zip(range(0, len(data), part_size), fetch.part_suffixes()):
        (out / f"{name}.tar.gz.{suffix}").write_bytes(data[i:i + part_size])


def test_fetch_coswara_joins_parts_and_unpacks(tmp_path):
    day = "20200418"
    source = tmp_path / "source"
    for person in ("p1", "p2"):
        (source / person).mkdir(parents=True)
        sf.write(source / person / "cough-heavy.wav", np.random.default_rng(1).normal(size=4000), 16000)
    server = tmp_path / "server"
    split_tar_gz(source, day, server / day, part_size=3000)
    assert len(list((server / day).iterdir())) >= 2             # really split into several parts
    raw = tmp_path / "raw"
    assert fetch.fetch_coswara(raw, days=(day,), base_url=server.as_uri()) == 2
    assert (raw / "coswara" / day / "p1" / "cough-heavy.wav").is_file()
    # the second run sees the marker and does not unpack again
    assert fetch.fetch_coswara(raw, days=(day,), base_url=server.as_uri()) == 2


def test_unpacking_refuses_paths_outside_the_target(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 4
        tar.addfile(info, io.BytesIO(b"evil"))
    part = tmp_path / "x.tar.gz.aa"
    part.write_bytes(buffer.getvalue())
    try:
        fetch.extract_parts([part], tmp_path / "out")
    except tarfile.TarError:
        pass
    assert not (tmp_path / "evil.txt").exists()
