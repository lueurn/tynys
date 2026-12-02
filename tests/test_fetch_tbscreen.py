"""scripts/fetch_tbscreen.py against a local web server that, like the real
one, answers HTTP Range requests. The test archive uses ZIP64 like TBscreen."""
import importlib.util
import struct
import sys
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_tbscreen", ROOT / "scripts/fetch_tbscreen.py")
fetch = importlib.util.module_from_spec(spec)
sys.modules["fetch_tbscreen"] = fetch
spec.loader.exec_module(fetch)


def as_big_zip64(data: bytes) -> bytes:
    """Rewrite a small zip the way a >4 GB archive looks: every file position is
    stored in a ZIP64 extra field and the end record points to a ZIP64 record."""
    eocd = data.rfind(b"PK\x05\x06")
    entries, cd_size, cd_offset = struct.unpack("<HII", data[eocd + 10:eocd + 20])
    cd, pos, new_cd = data[cd_offset:cd_offset + cd_size], 0, b""
    while pos < len(cd):
        n_name, n_extra, n_comment = struct.unpack("<HHH", cd[pos + 28:pos + 34])
        (offset,) = struct.unpack("<I", cd[pos + 42:pos + 46])
        end = pos + 46 + n_name + n_extra + n_comment
        extra = struct.pack("<HHQ", 0x0001, 8, offset)
        header = bytearray(cd[pos:pos + 46])
        header[30:32] = struct.pack("<H", n_extra + len(extra))
        header[42:46] = struct.pack("<I", 0xFFFFFFFF)
        name = cd[pos + 46:pos + 46 + n_name]
        old_extra = cd[pos + 46 + n_name:pos + 46 + n_name + n_extra]
        new_cd += bytes(header) + name + old_extra + extra + cd[pos + 46 + n_name + n_extra:end]
        pos = end
    zip64_at = cd_offset + len(new_cd)
    record = b"PK\x06\x06" + struct.pack("<QHHIIQQQQ", 44, 45, 45, 0, 0, entries, entries, len(new_cd), cd_offset)
    locator = b"PK\x06\x07" + struct.pack("<IQI", 0, zip64_at, 1)
    end_record = b"PK\x05\x06" + struct.pack("<HHHHIIH", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    return data[:cd_offset] + new_cd + record + locator + end_record


class RangeHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        data = path.read_bytes()
        first, last = self.headers["Range"].removeprefix("bytes=").split("-")
        first, last = int(first), min(int(last), len(data) - 1)
        body = data[first:last + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_downloads_only_the_requested_members(tmp_path):
    rng = np.random.default_rng(0)
    members = {
        "TBscreen/Metadata.csv": b"id,label\n1,TB\n2,control\n",
        "TBscreen/Passive Coughs/Audio_files/a.wav": rng.bytes(50_000),
        "TBscreen/Passive Coughs/Melspectrogram_numpy/a.npy": rng.bytes(200_000),
        "TBscreen/README.md": b"# readme\n" * 1000,
    }
    archive = tmp_path / "srv" / "data.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as z:
        for k, (name, data) in enumerate(members.items()):
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED if k % 2 else zipfile.ZIP_STORED
            with z.open(info, "w", force_zip64=True) as f:      # ZIP64 like the real archive
                f.write(data)

    archive.write_bytes(as_big_zip64(archive.read_bytes()))
    with zipfile.ZipFile(archive) as z:                 # still a valid zip for Python itself
        assert z.testzip() is None

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(archive.parent)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/data.zip"
    out = tmp_path / "out"
    try:
        fetch.main(["--url", url, "--out", str(out), "--list"])
        names = [e.name for e in fetch.read_index(out / "index.csv")]
        assert names == list(members)
        fetch.main(["--url", url, "--out", str(out), "--get", "*.csv", "*Audio_files/*.wav"])
    finally:
        server.shutdown()
    assert (out / "TBscreen/Metadata.csv").read_bytes() == members["TBscreen/Metadata.csv"]
    wav = "TBscreen/Passive Coughs/Audio_files/a.wav"
    assert (out / wav).read_bytes() == members[wav]
    assert not (out / "TBscreen/Passive Coughs/Melspectrogram_numpy/a.npy").exists()


def test_waits_for_the_network_at_the_start(monkeypatch):
    # overnight the Wi-Fi/DNS can drop: the first request must retry, not crash
    calls = []

    def flaky(self):
        calls.append(1)
        if len(calls) < 3:
            raise fetch.urllib.error.URLError("nodename nor servname provided, or not known")
        return 1234

    monkeypatch.setattr(fetch.RemoteFile, "_content_length_once", flaky)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    assert fetch.RemoteFile("https://example.invalid/x.zip").length == 1234
    assert len(calls) == 3
