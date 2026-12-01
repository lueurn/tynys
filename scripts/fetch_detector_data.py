"""
Download the open data for the COUGH DETECTOR, exactly the files behind the
documented result (docs/results.json, "detector").

  * ESC-50 (Piczak 2015, CC BY-NC 3.0): the metadata table, all 40 "coughing"
    clips and the first 12 clips (by file name) of each of the other 49
    classes = 628 five-second WAV files, about 270 MB.
  * Coswara (IISc Bangalore, CC BY 4.0): the recordings collected on
    2020-04-18, 2020-04-19, 2020-04-24 and 2020-05-05. On GitHub each day is a
    .tar.gz archive split into parts (.aa, .ab, ...); about 590 MB in total.
    They are unpacked into data/raw/coswara/<day>/<participant>/.

Everything comes from the datasets' public GitHub repositories
(raw.githubusercontent.com). Finished files are skipped, so an interrupted
download can simply be started again. Only the Python standard library and
pandas (already in requirements.txt) are used.

Usage (from the repository folder, inside the virtual environment):
    python scripts/fetch_detector_data.py                  # both datasets
    python scripts/fetch_detector_data.py --only esc50
    python scripts/fetch_detector_data.py --per-class 40   # all 2,000 ESC-50 clips

Then build the clips and train (docs/DATA.md, section 3.1):
    python -m tynys.adapters.public_cough esc50   --root data/raw/ESC-50-master --out data/clips/esc50 --per-class 12
    python -m tynys.adapters.public_cough coswara --root data/raw/coswara      --out data/clips/coswara
    python -m tynys.train_detector --data data/clips/esc50 data/clips/coswara --out runs/detector

Please cite both datasets (README, "Data and citations") and do not
re-publish the audio.
"""
from __future__ import annotations

import argparse
import io
import string
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                      # so "tynys" can be imported from scripts/
from tynys.adapters.public_cough import esc50_selection  # noqa: E402  (same rule as the adapter)

ESC50_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
COSWARA_URL = "https://raw.githubusercontent.com/iiscleap/Coswara-Data/master"
COSWARA_DAYS = ("20200418", "20200419", "20200424", "20200505")
USER_AGENT = "tynys-dataset-fetch/1.0"


def download(url: str, dest: Path, retries: int = 5) -> bool:
    """Save `url` to `dest`. Returns False if the file does not exist on the server.

    The data goes to `dest.part` first and is renamed only when complete, so a
    file that exists is always a whole file and is skipped on the next run.
    """
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            part.replace(dest)
            return True
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return False
            reason = f"HTTP {error.code}"
        except urllib.error.URLError as error:
            if isinstance(error.reason, FileNotFoundError):    # file:// URLs (tests)
                return False
            reason = str(error.reason)
        except OSError as error:                               # connection reset, timeout ...
            reason = str(error)
        if attempt == retries:
            raise SystemExit(f"could not download {url}: {reason}")
        wait = 3 * attempt
        print(f"  {reason}; retrying in {wait} s")
        time.sleep(wait)
    return False


def fetch_esc50(raw: Path, per_class: int | None, base_url: str = ESC50_URL) -> int:
    """Metadata + the selected audio files into raw/ESC-50-master. Returns the file count."""
    root = raw / "ESC-50-master"
    table = root / "meta" / "esc50.csv"
    if not download(f"{base_url}/meta/esc50.csv", table):
        raise SystemExit("ESC-50 metadata not found")
    files = list(esc50_selection(pd.read_csv(table), per_class)["filename"])
    for k, name in enumerate(files, 1):
        dest = root / "audio" / name
        if not download(f"{base_url}/audio/{name}", dest):
            raise SystemExit(f"ESC-50 file not found: {name}")
        with open(dest, "rb") as f:
            if f.read(4) != b"RIFF":
                dest.unlink()
                raise SystemExit(f"{name} is not a WAV file; run the script again")
        if k % 100 == 0 or k == len(files):
            print(f"  ESC-50: {k}/{len(files)} files")
    return len(files)


class _Chain(io.RawIOBase):
    """Reads several files one after another, as if they were one file."""

    def __init__(self, paths):
        self._paths = list(paths)
        self._file = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self._file is None:
                if not self._paths:
                    return 0
                self._file = open(self._paths.pop(0), "rb")
            n = self._file.readinto(buffer)
            if n:
                return n
            self._file.close()
            self._file = None

    def close(self):
        if self._file is not None:
            self._file.close()
        super().close()


def extract_parts(parts: list[Path], dest: Path) -> None:
    """Unpack a .tar.gz that was split into parts (.aa, .ab, ...) into `dest`.

    filter="data" refuses absolute paths, "../" tricks and links that point
    outside `dest`, so a damaged or hostile archive cannot write elsewhere.
    """
    if not hasattr(tarfile, "data_filter"):
        raise SystemExit("Please update Python (3.11.4 or newer is needed to unpack archives safely).")
    dest.mkdir(parents=True, exist_ok=True)
    with io.BufferedReader(_Chain(parts)) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
        tar.extractall(dest, filter="data")


def part_suffixes():
    """aa, ab, ..., az, ba, ... (the names produced by the Unix `split` tool)."""
    for first in string.ascii_lowercase:
        for second in string.ascii_lowercase:
            yield first + second


def fetch_coswara(raw: Path, days=COSWARA_DAYS, base_url: str = COSWARA_URL) -> int:
    """Download and unpack the given Coswara collection days. Returns the number of people."""
    out = raw / "coswara"
    for day in days:
        done = out / day / ".unpacked"
        if done.is_file():
            print(f"  Coswara {day}: already unpacked")
            continue
        parts = []
        for suffix in part_suffixes():
            dest = raw / "coswara_parts" / f"{day}.tar.gz.{suffix}"
            if not download(f"{base_url}/{day}/{day}.tar.gz.{suffix}", dest):
                break
            parts.append(dest)
        if not parts:
            raise SystemExit(f"Coswara day {day} not found")
        print(f"  Coswara {day}: {len(parts)} part(s) downloaded, unpacking")
        extract_parts(parts, out)
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text("ok\n")
    return len({p.parent for p in out.rglob("cough-heavy.wav")})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"), help="where to put the data (default: data/raw)")
    ap.add_argument("--only", choices=["esc50", "coswara"], help="download only one of the two datasets")
    ap.add_argument("--per-class", type=int, default=12,
                    help="ESC-50 files per non-cough class (default 12 = the documented run; 40 = all)")
    args = ap.parse_args(argv)
    raw = Path(args.raw)
    if args.only in (None, "esc50"):
        print("ESC-50 (CC BY-NC 3.0, Piczak 2015)")
        n = fetch_esc50(raw, args.per_class)
        print(f"  {n} files in {raw / 'ESC-50-master'}")
    if args.only in (None, "coswara"):
        print("Coswara (CC BY 4.0, IISc Bangalore)")
        n = fetch_coswara(raw)
        print(f"  {n} participants in {raw / 'coswara'}")


if __name__ == "__main__":
    main()
