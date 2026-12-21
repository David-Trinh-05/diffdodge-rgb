"""Exploratory (not PROTOCOL_real_v1): read the public VOID release (Wong et al., RA-L 2020; Intel RealSense D435i,
640x480 RGB + active-stereo depth aligned to RGB) over HTTP range requests, without downloading the 60 GB zip.

usage: python -m scripts.real.void_zip list INDEX.json            # central directory only, no image bytes
       python -m scripts.real.void_zip fetch INDEX.json NAMES.txt DEST   # only the listed members
Data: research use only (see the VOID repository licence). Nothing here is ever copied into the public repo.
"""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import struct
import sys
import time
import zipfile
import zlib

import requests

URL = ("https://yaleedu-my.sharepoint.com/:u:/g/personal/alex_wong_yale_edu/"
       "Ebwvk0Ji8HhNinmAcKI5vSkBEjJTIWlA8PXwKNQX_FvB7g?e=0Zqe7g&download=1")
BLOCK = 1 << 20


class Remote:
    """Resolve the share link once (cookies kept in the session), then serve byte ranges."""

    def __init__(self, url=URL):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "Mozilla/5.0"
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
        r.raise_for_status()
        if r.status_code != 206:
            raise IOError("server ignored the Range header")
        self.url = r.url
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def get(self, a, b):
        """Bytes a..b inclusive, with retries."""
        for k in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=180)
                if r.status_code == 206 and len(r.content) == b - a + 1:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(3 * (k + 1))
        raise IOError(f"range {a}-{b} failed")


class RangeFile(io.RawIOBase):
    """Seekable read-only view for zipfile; small reads go through a 1 MB block cache."""

    def __init__(self, remote):
        self.r, self.pos, self.cache = remote, 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.r.size + off
        return self.pos

    def read(self, n=-1):
        n = self.r.size - self.pos if n is None or n < 0 else min(n, self.r.size - self.pos)
        if n <= 0:
            return b""
        if n >= 4 * BLOCK:
            data = self.r.get(self.pos, self.pos + n - 1)
        else:
            out, p = bytearray(), self.pos
            while len(out) < n:
                bi = p // BLOCK
                if bi not in self.cache:
                    if len(self.cache) > 64:
                        self.cache.clear()
                    a = bi * BLOCK
                    self.cache[bi] = self.r.get(a, min(self.r.size, a + BLOCK) - 1)
                chunk = self.cache[bi][p - bi * BLOCK:][:n - len(out)]
                out += chunk
                p += len(chunk)
            data = bytes(out)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def cmd_list(index):
    remote = Remote()
    with zipfile.ZipFile(RangeFile(remote)) as z:
        rows = [dict(name=i.filename, size=i.file_size, csize=i.compress_size, off=i.header_offset,
                     method=i.compress_type, crc=i.CRC) for i in z.infolist()]
    Path(index).write_text(json.dumps(dict(url=URL, zip_size=remote.size, members=rows)) + "\n")
    print(f"{len(rows)} members, zip {remote.size / 1e9:.1f} GB -> {index}")


def fetch_one(remote, m, dest):
    out = dest / m["name"]
    if out.exists() and out.stat().st_size == m["size"]:
        return 0
    # local header: 30 bytes + name + extra (extra length may differ from the central directory)
    head = remote.get(m["off"], m["off"] + 29)
    sig, *_, n, e = struct.unpack("<IHHHHHIIIHH", head)
    if sig != 0x04034B50:
        raise IOError(f"bad local header for {m['name']}")
    a = m["off"] + 30 + n + e
    raw = remote.get(a, a + m["csize"] - 1) if m["csize"] else b""
    data = raw if m["method"] == 0 else zlib.decompress(raw, -15) if m["method"] == 8 else None
    if data is None or len(data) != m["size"] or (zlib.crc32(data) & 0xFFFFFFFF) != m["crc"]:
        raise IOError(f"size/CRC mismatch for {m['name']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return len(raw)


def cmd_fetch(index, names, dest):
    members = {m["name"]: m for m in json.loads(Path(index).read_text())["members"]}
    want = [members[x] for x in Path(names).read_text().split()]
    remote, dest = Remote(), Path(dest)
    with ThreadPoolExecutor(6) as ex:
        got = sum(ex.map(lambda m: fetch_one(remote, m, dest), want))
    print(f"{len(want)} members, {got / 1e6:.1f} MB transferred -> {dest}")


if __name__ == "__main__":
    {"list": cmd_list, "fetch": cmd_fetch}[sys.argv[1]](*sys.argv[2:])
