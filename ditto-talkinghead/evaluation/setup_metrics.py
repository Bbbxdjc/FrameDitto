"""Install pinned evaluation implementations and weights in the checkpoint directory."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile
import zipfile

import requests

METRICS_ROOT = Path("checkpoints/frameditto")
REPOSITORIES = {
    "syncnet": ("https://github.com/joonson/syncnet_python.git", "907c0b579c2e2d83f0eae1b2ac9e720cde4e5623"),
    "speech_features": ("https://github.com/jameslyons/python_speech_features.git", "e280ac2b5797a3445c34820b0110885cd6609e5f"),
    "torch_fidelity": ("https://github.com/toshas/torch-fidelity.git", "5da38ac55abe696c3ee0503b4ff45708780eec7b"),
}
WEIGHTS = {
    "syncnet_v2.model": ("https://huggingface.co/nawta/syncnet/resolve/578864b01530e0b5096c2435d27d5588d7029c44/syncnet_v2.model", 54_573_114, "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"),
    "inception.pth": ("https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth", 95_628_359, "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"),
    "i3d_torchscript.pt": ("https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1", 51_235_320, "bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2"),
    "buffalo_s.zip": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip", 127_607_557, "d85a87f503f691807cd8bb97128bdf7a0660326cd9cd02657127fa978bab8b5e"),
}


def checkout(item):
    name, (url, commit) = item
    directory = METRICS_ROOT / "vendor" / name
    if not (directory / ".git").exists():
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(directory)], check=True)
    git = ["git", "-C", str(directory)]
    result = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip() == commit:
        return
    subprocess.run([*git, "fetch", "-q", "--depth", "1", url, commit], check=True)
    subprocess.run([*git, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)


def fetch(item):
    name, (url, size, prefix) = item
    destination = METRICS_ROOT / name
    if destination.is_file() and destination.stat().st_size == size:
        return
    with tempfile.NamedTemporaryFile(dir=METRICS_ROOT, delete=False) as pending:
        temporary = Path(pending.name)
    digest = sha256()
    try:
        with requests.get(url, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(1024**2):
                    output.write(chunk)
                    digest.update(chunk)
        if temporary.stat().st_size != size or not digest.hexdigest().startswith(prefix):
            raise OSError(f"Unexpected file size or hash for {name}: {temporary.stat().st_size} bytes")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    METRICS_ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=7) as pool:
        operations = [pool.submit(checkout, item) for item in REPOSITORIES.items()]
        operations.extend(pool.submit(fetch, item) for item in WEIGHTS.items())
        for operation in operations:
            operation.result()

    face_model = METRICS_ROOT / "w600k_mbf.onnx"
    if not face_model.exists():
        with zipfile.ZipFile(METRICS_ROOT / "buffalo_s.zip") as archive:
            member = next(name for name in archive.namelist() if name.endswith("/w600k_mbf.onnx") or name == "w600k_mbf.onnx")
            pending = face_model.with_suffix(".pending")
            pending.write_bytes(archive.read(member))
            pending.replace(face_model)
    print(f"Evaluation dependencies ready in {METRICS_ROOT}")


if __name__ == "__main__":
    main()
