"""Fetch a fixed evaluation subset from the HDTF test-split redistribution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import re
import struct
import time
import zipfile
import zlib

import requests

REVISION = "6f9ed465f761b8378c690be4f86f090634281584"
BASE_URL = f"https://huggingface.co/datasets/global-optima-research/HDTF/resolve/{REVISION}"
ARCHIVE = f"{BASE_URL}/clips.zip"
ARCHIVE_SIZE = 5_112_746_845
SEED = 302
DEFAULT_ROOT = Path("tmp/frameditto/hdtf")
FIXED_MANIFEST = Path(__file__).with_name("hdtf_test100.json")
ENTRY = re.compile(r"^W[DR]A_(?P<speaker>[^_]+)_\d+_(?P<start>\d+)_(?P<end>\d+)\.mp4$")


def get_range(session, start, size):
    end = start + size - 1
    expected = f"bytes {start}-{end}/{ARCHIVE_SIZE}"
    for attempt in range(4):
        try:
            with session.get(ARCHIVE, headers={"Range": f"bytes={start}-{end}"},
                             timeout=45, stream=True) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != expected:
                    raise OSError(f"Expected {expected}, got {response.headers.get('Content-Range')}")
                data = response.content
                if len(data) != size:
                    raise OSError(f"Expected {size} bytes, got {len(data)}")
                return data
        except (OSError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(0.5 * (attempt + 1))


class RemoteZip(io.RawIOBase):
    """Seekable, read-only HTTP view of the archive."""
    def __init__(self, session):
        self.session = session
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        base = (0, self.position, ARCHIVE_SIZE)[whence]
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        remaining = max(0, ARCHIVE_SIZE - self.position)
        size = remaining if size < 0 else min(size, remaining)
        if not size:
            return b""
        data = get_range(self.session, self.position, size)
        self.position += size
        return data


def select_clips(count):
    response = requests.get(f"{BASE_URL}/test.txt", timeout=45)
    response.raise_for_status()
    names = sorted(set(response.text.splitlines()))
    random.Random(SEED).shuffle(names)
    clips = []
    speakers = set()
    for name in names:
        match = ENTRY.fullmatch(name)
        if not match:
            continue
        speaker = match["speaker"].rstrip("0123456789").casefold()
        if speaker in speakers:
            continue
        speakers.add(speaker)
        clips.append({
            "id": Path(name).stem,
            "speaker": speaker,
            "start_frame": int(match["start"]),
            "end_frame_inclusive": int(match["end"]),
            "fps": 25,
            "video": f"clips/{name}",
        })
        if len(clips) == count:
            return clips
    raise ValueError(f"Only {len(clips)} distinct speakers available in the source test list")


def fetch_clip(entry, destination):
    # Fetch the local ZIP header and member data in one request.
    with requests.Session() as session:
        size = min(entry.compress_size + 2 * 65_535 + 30, ARCHIVE_SIZE - entry.header_offset)
        block = get_range(session, entry.header_offset, size)
    signature, filename_size, extra_size = struct.unpack_from("<4s22xHH", block)
    if signature != b"PK\x03\x04":
        raise OSError(f"Invalid ZIP header for {entry.filename}")
    offset = 30 + filename_size + extra_size
    stored = block[offset:offset + entry.compress_size]
    if entry.compress_type == zipfile.ZIP_STORED:
        data = stored
    elif entry.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(stored, wbits=-15)
    else:
        raise OSError(f"Unsupported compression for {entry.filename}")
    if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
        raise OSError(f"ZIP integrity check failed for {entry.filename}")
    pending = destination.with_suffix(".part")
    pending.write_bytes(data)
    pending.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--count", type=int, help="draw a separate development sample from the upstream test list")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if (args.count is not None and args.count < 1) or args.workers < 1:
        parser.error("count and workers must be positive")
    if args.count is None:
        manifest = json.loads(FIXED_MANIFEST.read_text())
    else:
        manifest = {
            "dataset": f"FrameDitto HDTF development sample ({args.count} clips)",
            "source_revision": REVISION, "source_split": "test.txt",
            "seed": SEED, "clips": select_clips(args.count),
        }
    clips = manifest["clips"]
    (args.output / "clips").mkdir(parents=True, exist_ok=True)

    with requests.Session() as session, zipfile.ZipFile(RemoteZip(session)) as source:
        work = [(source.getinfo(clip["video"]), args.output / clip["video"]) for clip in clips]

    def download(item):
        entry, path = item
        if not path.is_file() or path.stat().st_size != entry.file_size:
            fetch_clip(entry, path)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for number, _ in enumerate(pool.map(download, work), 1):
            if number in (1, len(clips)) or number % 10 == 0:
                print(f"HDTF clips {number}/{len(clips)}", flush=True)

    path = args.output / "manifest.json"
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.replace(path)
    print(path)


if __name__ == "__main__":
    main()
