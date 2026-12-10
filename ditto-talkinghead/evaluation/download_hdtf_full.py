"""Download, verify, and extract the 400-video HDTF redistribution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import time
import zipfile

import requests

from evaluation.prepare_hdtf import BASE_URL

SIZE = 5_243_344_849
SHA256 = "482074817bc256351b873f3b1af9aa0f4709a449b0c82ba32210885583c28a23"
PART_SIZE = 32 * 1024**2
ANNOTATIONS_REVISION = "bbde889bbab954c9a9ebcabe9962885c29f2165e"
ANNOTATIONS_REPO = f"https://github.com/MRzzm/HDTF/tree/{ANNOTATIONS_REVISION}/HDTF_dataset"


def download_part(item):
    start, directory = item
    end = min(start + PART_SIZE, SIZE) - 1
    path = directory / f"{start:012d}"
    if path.is_file() and path.stat().st_size == end - start + 1:
        return path
    temporary = path.with_suffix(".pending")
    for attempt in range(5):
        try:
            with requests.get(f"{BASE_URL}/videos.zip", headers={"Range": f"bytes={start}-{end}"},
                              timeout=(20, 90), stream=True) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise OSError(f"Unexpected range for part {start}: {response.headers.get('Content-Range')}")
                with temporary.open("wb") as output:
                    for block in response.iter_content(1024**2):
                        output.write(block)
            if temporary.stat().st_size != end - start + 1:
                raise OSError(f"Incomplete part {start}")
            temporary.replace(path)
            return path
        except (OSError, requests.RequestException):
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


def assemble(archive, parts):
    pending = archive.with_suffix(".pending")
    digest = sha256()
    with pending.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                for block in iter(lambda: source.read(1024**2), b""):
                    output.write(block)
                    digest.update(block)
    if digest.hexdigest() != SHA256:
        raise OSError(f"SHA-256 mismatch for {pending}")
    pending.replace(archive)
    for part in parts:
        part.unlink()
    parts[0].parent.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tmp/frameditto/hdtf/full"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "videos.zip"
    if not archive.is_file():
        directory = args.output / ".parts"
        directory.mkdir(exist_ok=True)
        work = [(offset, directory) for offset in range(0, SIZE, PART_SIZE)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            parts = []
            for path in pool.map(download_part, work):
                parts.append(path)
                if len(parts) % 10 == 0 or len(parts) == len(work):
                    print(f"HDTF archive {len(parts)}/{len(work)} verified ranges", flush=True)
        assemble(archive, parts)
    elif archive.stat().st_size != SIZE:
        raise OSError(f"Unexpected archive size: {archive}")

    with zipfile.ZipFile(archive) as source:
        videos = [info for info in source.infolist() if info.filename.endswith(".mp4")]
        if len(videos) != 400:
            raise OSError(f"Expected 400 HDTF videos, found {len(videos)}")
        video_dir = args.output / "videos"
        video_dir.mkdir(exist_ok=True)
        for info in videos:
            destination = video_dir / Path(info.filename).name
            if destination.is_file() and destination.stat().st_size == info.file_size:
                continue
            temporary = destination.with_suffix(".pending")
            with source.open(info) as incoming, temporary.open("wb") as output:
                shutil.copyfileobj(incoming, output, 1024**2)
            temporary.replace(destination)
    for name in ("train.txt", "val.txt", "test.txt"):
        response = requests.get(f"{BASE_URL}/{name}", timeout=30)
        response.raise_for_status()
        (args.output / name).write_bytes(response.content)
    annotations = args.output / "annotations"
    annotations.mkdir(exist_ok=True)
    tags = ("annotion_time", "crop_ratio", "crop_wh", "resolution", "video_url")
    names = (f"{group}_{tag}.txt" for group in ("RD", "WDA", "WRA") for tag in tags)
    for name in names:
        destination = annotations / name
        if not destination.is_file():
            url = f"https://raw.githubusercontent.com/MRzzm/HDTF/{ANNOTATIONS_REVISION}/HDTF_dataset/{name}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            destination.write_bytes(response.content)
    (annotations / "SOURCE.txt").write_text(ANNOTATIONS_REPO + "\n")
    source_ids = {
        f"{group}_{line.split()[0]}"
        for group in ("RD", "WDA", "WRA")
        for line in (annotations / f"{group}_video_url.txt").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    }
    mirrored_ids = {re.sub(r"_\d{3}$", "", Path(info.filename).stem) for info in videos}
    coverage = {
        "archive_revision": BASE_URL.split("/")[-1],
        "archive_sha256": SHA256,
        "video_files": len(videos),
        "annotated_sources": len(source_ids),
        "matched_sources": len(source_ids & mirrored_ids),
        "missing_source_ids": sorted(source_ids - mirrored_ids),
    }
    (args.output / "source_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(f"Verified and extracted {len(videos)} HDTF videos in {video_dir}")


if __name__ == "__main__":
    main()
