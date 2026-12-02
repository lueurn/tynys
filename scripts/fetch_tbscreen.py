"""
Download only the parts of the TBscreen dataset that Tynys needs.

The TBscreen archive (University of Washington, Kenya cough study) is ONE zip
file of about 395 GB: https://dataset.cs.washington.edu/shwetak/TBscreen_Dataset.zip
Almost all of it is pre-computed spectrogram/scalogram arrays. Tynys needs only
the raw .wav coughs and the CSV tables, which are a small fraction.

How it works (no special libraries, only the Python standard library):
  * A zip file ends with a "central directory": a table of contents with every
    file's name, size and position inside the archive.
  * The web server supports HTTP "Range" requests ("give me bytes X to Y").
  * So we read the table of contents from the end of the file (about 30 MB),
    then download only the byte ranges of the files we want, and unpack them.

Usage (run on your own computer, from the repository folder):
    python scripts/fetch_tbscreen.py --list                       # index -> data/raw/tbscreen/index.csv
    python scripts/fetch_tbscreen.py --get "*.csv" "*.md"         # tables and README
    python scripts/fetch_tbscreen.py --get "*Audio_files/*.wav"   # raw coughs
    python scripts/fetch_tbscreen.py --get "*.wav" --dry-run      # only show what would be downloaded

Downloads can be interrupted and restarted: finished files are skipped.
Please cite the dataset (see README) and do not re-publish the audio.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

URL = "https://dataset.cs.washington.edu/shwetak/TBscreen_Dataset.zip"
USER_AGENT = "tynys-dataset-fetch/1.0"


@dataclass
class Entry:
    name: str
    method: int          # 0 = stored, 8 = deflate
    crc32: int
    compressed: int
    size: int
    offset: int          # position of the "local file header" in the archive


class RemoteFile:
    """Read byte ranges of a file on a web server (HTTP Range requests)."""

    def __init__(self, url: str, retries: int = 15):   # 15 tries = about 10 minutes (Wi-Fi drops overnight)
        self.url = url
        self.retries = retries
        self.length = self._content_length()

    def _open(self, headers):
        request = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT, **headers})
        return urllib.request.urlopen(request, timeout=60)

    def _content_length(self) -> int:
        for attempt in range(self.retries):            # the network may be down at the start too
            try:
                return self._content_length_once()
            except OSError as exc:                     # URLError is an OSError
                if attempt == self.retries - 1:
                    raise
                wait = min(60, 2 ** attempt)
                print(f"  retry in {wait} s ({exc})", file=sys.stderr)
                time.sleep(wait)
        raise AssertionError("unreachable")

    def _content_length_once(self) -> int:
        with self._open({"Range": "bytes=0-0"}) as r:
            content_range = r.headers.get("Content-Range", "")
            if r.status != 206 or "/" not in content_range:
                raise SystemExit("The server does not support Range requests.")
            return int(content_range.rsplit("/", 1)[1])

    def read(self, start: int, length: int) -> bytes:
        for attempt in range(self.retries):
            try:
                with self._open({"Range": f"bytes={start}-{start + length - 1}"}) as r:
                    data = r.read()
                if len(data) == length:
                    return data
                raise IOError(f"short read: {len(data)} of {length} bytes")
            except Exception as exc:                       # network hiccup: wait and retry
                if attempt == self.retries - 1:
                    raise
                wait = min(60, 2 ** attempt)
                print(f"  retry in {wait} s ({exc})", file=sys.stderr)
                time.sleep(wait)
        raise AssertionError("unreachable")

    def stream(self, start: int, length: int, chunk: int = 8 << 20):
        """Yield the range [start, start+length) in chunks of 8 MB."""
        done = 0
        while done < length:
            n = min(chunk, length - done)
            yield self.read(start + done, n)
            done += n


def read_central_directory(remote: RemoteFile) -> list[Entry]:
    """Find and parse the zip's table of contents (supports ZIP64 > 4 GB)."""
    tail_len = min(remote.length, 1 << 16)
    tail = remote.read(remote.length - tail_len, tail_len)
    eocd = tail.rfind(b"PK\x05\x06")                       # End Of Central Directory
    if eocd < 0:
        raise SystemExit("not a zip file (no end-of-central-directory record)")
    entries, cd_size, cd_offset = struct.unpack("<HII", tail[eocd + 10:eocd + 20])
    locator = tail.rfind(b"PK\x06\x07", 0, eocd)           # ZIP64 locator, just before it
    if locator >= 0:
        (zip64_offset,) = struct.unpack("<Q", tail[locator + 8:locator + 16])
        record = remote.read(zip64_offset, 56)
        if record[:4] != b"PK\x06\x06":
            raise SystemExit("broken ZIP64 record")
        entries, cd_size, cd_offset = struct.unpack("<QQQ", record[32:56])
    print(f"archive: {remote.length / 1e9:.1f} GB, {entries} files, table of contents {cd_size / 1e6:.1f} MB")
    data = b"".join(remote.stream(cd_offset, cd_size))
    return parse_central_directory(data)


def parse_central_directory(data: bytes) -> list[Entry]:
    out, pos = [], 0
    while pos + 46 <= len(data) and data[pos:pos + 4] == b"PK\x01\x02":
        (flags, method, _time, _date, crc, comp, size, n_name, n_extra, n_comment,
         _disk, _iattr, _eattr, offset) = struct.unpack("<HHHHIIIHHHHHII", data[pos + 8:pos + 46])
        raw_name = data[pos + 46:pos + 46 + n_name]
        name = raw_name.decode("utf-8" if flags & 0x800 else "cp437")
        extra = data[pos + 46 + n_name:pos + 46 + n_name + n_extra]
        # ZIP64 "extra field" 0x0001 holds the 8-byte values that did not fit
        i = 0
        while i + 4 <= len(extra):
            tag, length = struct.unpack("<HH", extra[i:i + 4])
            if tag == 0x0001:
                values = iter(struct.unpack(f"<{length // 8}Q", extra[i + 4:i + 4 + (length // 8) * 8]))
                if size == 0xFFFFFFFF:
                    size = next(values)
                if comp == 0xFFFFFFFF:
                    comp = next(values)
                if offset == 0xFFFFFFFF:
                    offset = next(values)
            i += 4 + length
        out.append(Entry(name, method, crc, comp, size, offset))
        pos += 46 + n_name + n_extra + n_comment
    return out


def download(remote: RemoteFile, entry: Entry, target: Path) -> None:
    """Fetch one member: read its local header, then its (compressed) bytes."""
    header = remote.read(entry.offset, 30)
    if header[:4] != b"PK\x03\x04":
        raise IOError(f"{entry.name}: bad local header")
    n_name, n_extra = struct.unpack("<HH", header[26:30])
    start = entry.offset + 30 + n_name + n_extra
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    crc = 0
    inflater = zlib.decompressobj(-15) if entry.method == 8 else None
    if entry.method not in (0, 8):
        raise IOError(f"{entry.name}: unsupported compression method {entry.method}")
    with open(partial, "wb") as f:
        for chunk in remote.stream(start, entry.compressed):
            data = inflater.decompress(chunk) if inflater else chunk
            crc = zlib.crc32(data, crc)
            f.write(data)
        if inflater:
            tail = inflater.flush()
            crc = zlib.crc32(tail, crc)
            f.write(tail)
    if crc != entry.crc32 or partial.stat().st_size != entry.size:
        partial.unlink()
        raise IOError(f"{entry.name}: checksum mismatch, try again")
    partial.replace(target)


def write_index(entries: list[Entry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "size", "compressed", "method", "offset", "crc32"])
        for e in entries:
            w.writerow([e.name, e.size, e.compressed, e.method, e.offset, e.crc32])


def read_index(path: Path) -> list[Entry]:
    with open(path, newline="") as f:
        return [Entry(r["name"], int(r["method"]), int(r["crc32"]), int(r["compressed"]),
                      int(r["size"]), int(r["offset"])) for r in csv.DictReader(f)]


def summary(entries: list[Entry]) -> None:
    """Size per top-level folder, so you know what you are about to download."""
    groups: dict[str, list[int]] = {}
    for e in entries:
        parts = e.name.split("/")
        key = "/".join(parts[:3]) if len(parts) > 3 else "/".join(parts[:-1]) or "(top level)"
        g = groups.setdefault(key, [0, 0])
        g[0] += 1
        g[1] += e.size
    for key, (n, size) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:40]:
        print(f"{size / 1e9:9.2f} GB  {n:7d} files  {key}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", default="data/raw/tbscreen")
    ap.add_argument("--list", action="store_true", help="download the table of contents and show sizes")
    ap.add_argument("--get", nargs="*", default=[], help="file patterns to download, e.g. '*.csv'")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="files downloaded at the same time")
    args = ap.parse_args(argv)

    out = Path(args.out)
    index = out / "index.csv"
    remote = RemoteFile(args.url)
    if args.list or not index.exists():
        entries = read_central_directory(remote)
        write_index(entries, index)
        print(f"table of contents -> {index}")
    else:
        entries = read_index(index)
    if args.list:
        summary(entries)

    wanted = [e for e in entries if not e.name.endswith("/")
              and any(fnmatch.fnmatch(e.name, p) for p in args.get)]
    total = sum(e.size for e in wanted)
    print(f"{len(wanted)} files match, {total / 1e9:.2f} GB")
    if args.dry_run:
        for e in wanted[:20]:
            print("  ", e.name)
        return
    todo = [e for e in wanted
            if not ((out / e.name).exists() and (out / e.name).stat().st_size == e.size)]   # skip finished files
    print(f"{len(wanted) - len(todo)} already downloaded, {len(todo)} to go ({args.workers} at a time)")
    # Most members are small (0.1 MB), so the time goes into round trips to the
    # server: several downloads at once make it many times faster.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k, e in enumerate(pool.map(lambda e: download(remote, e, out / e.name) or e, todo), 1):
            if k % 100 == 0 or e.size > 50e6:
                print(f"[{k}/{len(todo)}] {e.name} ({e.size / 1e6:.1f} MB)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
