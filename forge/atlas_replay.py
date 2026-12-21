"""Rehydrate only the original evaluation images from the split OS-Atlas ZIP."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
from threading import local
import time
import zipfile
import zlib

import requests

from windows_data import BASE


RESULTS = Path(__file__).resolve().parents[1] / "results"
PARTS = (20971520000, 20971520000, 20971520000, 8547094907)
LOCAL = local()


def read_range(index, start, size):
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
    url = BASE + "windows_image_a" + "abcd"[index]
    end = start + size - 1
    for retry in range(4):
        try:
            with LOCAL.client.get(url, headers={"Range":f"bytes={start}-{end}"},
                                  stream=True, timeout=(12, 60)) as r:
                if r.status_code == 206 and r.headers.get("Content-Range") == f"bytes {start}-{end}/{PARTS[index]}":
                    chunk = r.raw.read(size)
                    if len(chunk) == size:
                        return chunk
        except (requests.RequestException, OSError):
            pass
        time.sleep(2**retry)
    raise IOError(f"Cannot read part {index} at {start} ({size} bytes)")


class Archive(io.RawIOBase):
    """Only the central directory and ZIP64 footer are read through zipfile."""
    pos = 0

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, sum(PARTS))[whence]+offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        if size < 0:
            size = sum(PARTS)-self.pos
        if size > 32 << 20 or self.pos < 0:
            raise ValueError("Unbounded range")
        data = bytearray()
        offset = self.pos
        for i, length in enumerate(PARTS):
            if offset >= length:
                offset -= length
                continue
            n = min(length-offset, size-len(data))
            if not n:
                break
            data.extend(read_range(i, offset, n))
            offset = 0
        self.pos += len(data)
        return bytes(data)


def fetch(info):
    if info.compress_type or info.file_size > 48 << 20 or Path(info.filename).name != info.filename:
        raise ValueError("Unexpected ZIP entry")
    out = RESULTS/"atlas_eval"/info.filename
    if out.exists() and zlib.crc32(out.read_bytes()) == info.CRC:
        return
    source = Archive()
    source.seek(info.header_offset)
    data = source.read(info.file_size + 512)
    n, extra = struct.unpack_from("<HH", data, 26)
    start = 30+n+extra
    image = data[start:start+info.file_size]
    if (not data.startswith(b"PK\x03\x04") or data[30:30+n].decode() != info.filename
            or len(image) != info.file_size or zlib.crc32(image) != info.CRC):
        raise IOError("Image integrity check failed")
    tmp = out.with_suffix(".part")
    tmp.write_bytes(image)
    tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("dev","test","both"), default="both")
    args = p.parse_args()
    folder = RESULTS/"nyx_ground"
    manifest = (folder/"splits.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == json.loads((folder/"verified.json").read_bytes())["files"]["splits.json"]
    (RESULTS/"atlas_eval").mkdir(exist_ok=True)
    with zipfile.ZipFile(Archive()) as archive:
        for part, rows in json.loads(manifest).items():
            if args.split not in ("both",part):
                continue
            infos = [archive.getinfo(name) for name in dict.fromkeys(r[0] for r in rows)]
            with ThreadPoolExecutor(max_workers=5) as pool:
                for i,_ in enumerate(pool.map(fetch, infos), 1):
                    if i%32 == 0 or i == len(infos):
                        print(part, i, "of", len(infos), flush=True)
