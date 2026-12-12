"""Selectively fetch members of the remote CircuitNet 3.0 zip via HTTP range requests.

The full archive is 1.03 GB, but the unmapped RTL needed for Increment 2 is ~19 MB. Only the
zip central directory (~9 MB) and the requested members are transferred.

Usage:
    python scripts/fetch_circuitnet_subset.py                       # RTL + ast_mutator.py
    python scripts/fetch_circuitnet_subset.py --pattern "dataset/Final/2612_register/*"
"""
import argparse
import fnmatch
import io
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests
from tqdm import tqdm

URL = "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0/resolve/main/circuitNetv3.zip"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "circuitnet_raw")
DEFAULT_PATTERNS = [
    "circuitNetv3/dataset/RTL/*.v",
    "circuitNetv3/dataset_augment/RTL/*.v",
    "circuitNetv3/dataset_augment/ast_mutator.py",
]
BLOCK = 256 * 1024  # read-ahead so tiny members cost one request, not three


class RangeFile(io.RawIOBase):
    def __init__(self, url, size=None, session=None):
        self.s = session or requests.Session()
        if size is None:
            r = self.s.head(url, allow_redirects=True)
            r.raise_for_status()
            url, size = r.url, int(r.headers["content-length"])
        self.url, self.size, self.pos = url, size, 0
        self._buf_start, self._buf = 0, b""

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _fetch(self, start, n):
        end = min(self.size, start + max(n, BLOCK)) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
        r.raise_for_status()
        self._buf_start, self._buf = start, r.content

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        lo, hi = self._buf_start, self._buf_start + len(self._buf)
        if not (lo <= self.pos and self.pos + n <= hi):
            self._fetch(self.pos, n)
            lo = self._buf_start
        out = self._buf[self.pos - lo:self.pos - lo + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_remote(url=URL):
    head = RangeFile(url)
    return head, zipfile.ZipFile(io.BufferedReader(head, 1 << 20))


def fetch(patterns=None, out_dir=OUT_DIR, workers=16):
    patterns = patterns or DEFAULT_PATTERNS
    head, z = open_remote()
    infos = [i for i in z.infolist() if not i.is_dir()
             and any(fnmatch.fnmatch(i.filename, p) for p in patterns)]
    infos = [i for i in infos if not os.path.exists(os.path.join(out_dir, i.filename))]
    print(f"{len(infos)} members to fetch ({sum(i.file_size for i in infos) / 1e6:.1f} MB uncompressed)")
    # one ZipFile per thread (zipfile objects are not safe to share for concurrent reads)
    tl = threading.local()

    def work_t(info):
        if not hasattr(tl, "zf"):
            rf = RangeFile(head.url, head.size)
            tl.zf = zipfile.ZipFile(io.BufferedReader(rf, 1 << 20))
            tl.zf.filelist = z.filelist          # reuse central directory, avoid re-reading 9 MB
            tl.zf.NameToInfo = z.NameToInfo
        data = tl.zf.read(info)
        dest = os.path.join(out_dir, info.filename)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)

    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(work_t, infos), total=len(infos), desc="fetch"))
    print("done ->", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", action="append", help="fnmatch pattern(s) relative to zip root; repeatable")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    fetch([("circuitNetv3/" + p if not p.startswith("circuitNetv3/") else p) for p in a.pattern] if a.pattern else None,
          workers=a.workers)
