"""
Download the parts of the Zambia dataset (Kaggle: googlehealthai/google-health-ai)
that Tynys needs: the metadata/codebook CSVs and the audio folders
("Audio-Recorder-<site>", "<site> Phone A|B|C"). The chest X-ray images
(Google_AI_Anonymized_images, DICOM) are skipped: Tynys does not use them.

The whole dataset is about 84 GB; the selected part about 82 GB.

How it works:
  * The Kaggle API lists every file with its size (page by page) -> index.csv.
  * Files are downloaded ONE BY ONE (a few in parallel), so no file needs
    twice its space for a zip and no single file is bigger than about 0.1 GB.
  * Each file goes to data/raw/zambia/.part/ first and is moved to its place
    only when its size matches the list, so a file that exists with the right
    size is complete and is skipped on the next run.
  * If there is not enough free space for everything (+ 10 GB reserve), the
    folders are taken in this order as far as they fit: metadata, Phone C,
    Phone B, Phone A, Recorder. The devices that are complete are written to
    data/raw/zambia/devices.txt (for `tynys.adapters.zambia --devices`).

Needs a Kaggle API token (https://www.kaggle.com/settings -> API), saved as
~/.kaggle/access_token or ~/.kaggle/kaggle.json, and the dataset's terms
accepted on its Kaggle page by the account owner (an adult, see docs/DATA.md).

Usage (from the repository folder, inside the virtual environment).
List the files and the size of each folder (writes index.csv):
    python scripts/fetch_zambia.py --list
Download the selected files (run it again to resume after an interruption):
    python scripts/fetch_zambia.py --get
The same with the defaults written out:
    python scripts/fetch_zambia.py --get --workers 4 --reserve-gb 10

Please cite the dataset (README) and do not re-publish the audio.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
import sys
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATASET = "googlehealthai/google-health-ai"
PRIORITY = ("Metadata", "Phone C", "Phone B", "Phone A", "Recorder")


def group_of(name: str) -> str | None:
    """Which selection group a file belongs to, or None if Tynys does not need it."""
    top = name.split("/")[0]
    if top.startswith("Metadata"):
        return "Metadata" if name.lower().endswith(".csv") else None
    m = re.match(r"^.*\s(Phone [ABC])$", top)
    if m:
        return m.group(1)
    if top.startswith("Audio-Recorder-"):
        return "Recorder"
    return None


def api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("The kaggle package is missing. Install it once with:  pip install kaggle")
    a = KaggleApi()
    a.authenticate()
    return a


def list_files(out: Path) -> list[tuple[str, int]]:
    a = api()
    rows, token = [], None
    while True:
        r = a.dataset_list_files(DATASET, page_token=token, page_size=200)
        rows += [(f.name, int(f.total_bytes)) for f in r.files]
        token = r.next_page_token
        if not token:
            break
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "size"])
        w.writerows(rows)
    return rows


def read_index(out: Path) -> list[tuple[str, int]]:
    with open(out / "index.csv") as fh:
        return [(r["name"], int(r["size"])) for r in csv.DictReader(fh)]


def summary(rows) -> None:
    by_top = defaultdict(lambda: [0, 0, False])
    for name, size in rows:
        entry = by_top[name.split("/")[0]]
        entry[0] += 1
        entry[1] += size
        entry[2] |= group_of(name) is not None
    for top, (n, size, take) in sorted(by_top.items()):
        print(f"{size / 1e9:8.2f} GB {n:6d} files  {'take' if take else 'skip'}  {top}")
    print(f"{sum(s for _, s in rows) / 1e9:8.2f} GB {len(rows):6d} files  total")


def is_complete(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


def fetch_one(a, name: str, size: int, out: Path, retries: int = 6) -> None:
    dest = out / name
    stage = out / ".part" / hashlib.sha1(name.encode()).hexdigest()[:16]
    for attempt in range(retries):
        try:
            shutil.rmtree(stage, ignore_errors=True)
            stage.mkdir(parents=True)
            a.dataset_download_file(DATASET, name, path=str(stage), force=True, quiet=True)
            got = stage / name
            if not got.exists():                        # some CLI versions zip single files
                for z in list(stage.rglob("*.zip")):
                    with zipfile.ZipFile(z) as zf:
                        zf.extractall(z.parent)
                    z.unlink()
                if not got.exists():
                    found = [p for p in stage.rglob("*") if p.is_file()]
                    got = found[0] if len(found) == 1 else got
            if not is_complete(got, size):
                raise OSError(f"size {got.stat().st_size if got.exists() else 'missing'} != {size}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(got, dest)
            shutil.rmtree(stage, ignore_errors=True)
            return
        except Exception as err:                        # network, 429, 5xx, size mismatch
            if "403" in str(err) or "Forbidden" in str(err):
                raise SystemExit(f"Kaggle refused {name!r} (403): accept the dataset's terms on its Kaggle page") from err
            wait = min(600, 10 * 2 ** attempt)
            print(f"  retry {attempt + 1}/{retries} in {wait}s: {name}: {err}", flush=True)
            time.sleep(wait)
    shutil.rmtree(stage, ignore_errors=True)
    raise OSError(f"failed after {retries} attempts: {name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/zambia")
    ap.add_argument("--list", action="store_true", help="list the dataset's files -> index.csv")
    ap.add_argument("--get", action="store_true", help="download the selected files")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reserve-gb", type=float, default=10.0, help="free space that must stay on the disk")
    args = ap.parse_args(argv)
    out = Path(args.out)

    rows = list_files(out) if args.list or not (out / "index.csv").exists() else read_index(out)
    if args.list:
        summary(rows)
    if not args.get:
        return 0

    groups = defaultdict(list)
    for name, size in rows:
        g = group_of(name)
        if g:
            groups[g].append((name, size))
    if not any(n.endswith("GHAI_Final_Data_2023.csv") for n, _ in groups["Metadata"]):
        raise SystemExit("GHAI_Final_Data_2023.csv is not in the file list")

    budget = shutil.disk_usage(out).free - args.reserve_gb * 1e9
    todo, devices = [], []
    for g in PRIORITY:
        missing = [(n, s) for n, s in groups[g] if not is_complete(out / n, s)]
        need = sum(s for _, s in missing)
        if need > budget:
            print(f"not enough space for {g}: needs {need / 1e9:.2f} GB, {budget / 1e9:.2f} GB left above the reserve")
            break
        budget -= need
        todo += missing
        if g != "Metadata":
            devices.append(g)
    total = sum(s for _, s in todo)
    print(f"selected: {', '.join(['Metadata'] + devices)}; to download: {len(todo)} files, {total / 1e9:.2f} GB", flush=True)

    done = {"bytes": 0, "n": 0}
    lock, local, t0 = threading.Lock(), threading.local(), time.time()

    def job(item):
        if not hasattr(local, "api"):
            local.api = api()
        fetch_one(local.api, *item, out)

    todo.sort(key=lambda it: (group_of(it[0]) != "Metadata", it[0]))   # metadata first
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(job, it): it for it in todo}
        for fut in as_completed(futures):
            name, size = futures[fut]
            try:
                fut.result()
            except SystemExit:
                pool.shutdown(cancel_futures=True)
                raise
            except Exception as err:
                failed.append(name)
                print(f"FAILED {name}: {err}", flush=True)
                continue
            with lock:
                done["bytes"] += size
                done["n"] += 1
                rate = done["bytes"] / max(1e-9, time.time() - t0)
                eta = (total - done["bytes"]) / rate if rate else 0
                print(f"{done['n']}/{len(todo)} files, {done['bytes'] / 1e9:.2f}/{total / 1e9:.2f} GB, "
                      f"{rate / 1e6:.1f} MB/s, ETA {eta / 3600:.1f} h  {name}", flush=True)

    complete = [g for g in devices if all(is_complete(out / n, s) for n, s in groups[g])]
    (out / "devices.txt").write_text("\n".join(complete) + "\n")
    print(f"complete devices: {complete}")
    if failed:
        print(f"{len(failed)} files failed; run again to retry them")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
