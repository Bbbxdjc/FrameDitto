#!/usr/bin/env bash
set -euo pipefail

mode=full
case "${1:-}" in
    '') ;;
    --demo-only) mode=demo ;;
    --no-full-hdtf) mode=subset ;;
    -h|--help)
        cat <<'HELP'
Usage: bash install.sh [--demo-only | --no-full-hdtf]

Set up Classical and Ditto on Linux x86_64.

  --demo-only     Install the demo environments and official TensorRT weights.
  --no-full-hdtf  Install all official weights, evaluators, and 100 HDTF clips.
  Default         Also download and unpack the full HDTF archive (about 10.5 GB).

Requires Conda, a C compiler, and network access. Evaluation setup also uses
Git. Set CONDA_EXE if Conda is outside your PATH.
HELP
        exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf 'Pass at most one option. See --help.\n' >&2
    exit 2
fi

cd "$(dirname -- "${BASH_SOURCE[0]}")"
repo_root=$(pwd -P)
root="$repo_root/ditto-talkinghead"
classical_prefix="$repo_root/classical/.venv"
classical_python="$classical_prefix/bin/python"
conda_bin=${CONDA_EXE:-conda}
prefix="$root/.conda-env"
python="$prefix/bin/python"
runtime="$root/tmp/frameditto/runtime"
cudnn="$runtime/cudnn8/nvidia/cudnn/lib"

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    printf 'This installer uses the Linux x86_64 Ditto environment.\n' >&2
    exit 1
fi
command -v "$conda_bin" >/dev/null || { printf 'Conda is required. Set CONDA_EXE or add conda to PATH.\n' >&2; exit 1; }
cd "$root"

printf 'Setting up the Classical Python environment\n'
if [[ ! -x "$classical_python" ]]; then
    "$conda_bin" create --yes --prefix "$classical_prefix" --override-channels \
        --channel conda-forge python=3.11 'ffmpeg=*=gpl*' tk portaudio
fi
"$classical_python" -m pip install -r "$repo_root/classical/requirements-mic.txt"
(
    cd "$repo_root"
    export PATH="$classical_prefix/bin:$PATH"
    if ! "$classical_prefix/bin/ffmpeg" -hide_banner -encoders 2>/dev/null |
        awk '$2 == "libx264" { found = 1 } END { exit !found }'; then
        printf 'Classical needs FFmpeg with libx264. Install conda-forge ffmpeg=*=gpl* in %s.\n' "$classical_prefix" >&2
        exit 1
    fi
    ffprobe -version >/dev/null
    "$classical_python" -B -m classical --help >/dev/null
)

printf 'Setting up the Ditto Python environment\n'
if [[ ! -x "$python" ]]; then
    "$conda_bin" env create --prefix "$prefix" --file "$root/environment.yaml"
fi
"$python" -m pip install 'onnxruntime-gpu==1.20.2' 'onnx==1.17.0' \
    'fastapi>=0.115,<1' 'uvicorn>=0.32,<1' 'python-multipart>=0.0.18,<1' 'websockets>=13,<17'

mkdir -p "$runtime"
if [[ ! -f "$cudnn/libcudnn.so.8" ]]; then
    # TensorRT 8 uses cuDNN 8, while the PyTorch environment uses cuDNN 9.
    "$python" -m pip install --no-deps --upgrade --target "$runtime/cudnn8" \
        'nvidia-cudnn-cu12==8.9.7.29'
fi
site_packages=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:"$LD_LIBRARY_PATH"}\n' \
    "$cudnn:$site_packages/tensorrt_libs:$site_packages/nvidia/cublas/lib:$site_packages/nvidia/cuda_runtime/lib:$prefix/lib" \
    > "$runtime/activate.sh"
source "$runtime/activate.sh"
"$python" -B -c 'from core.utils import tensorrt_utils; from realtime_web import app'

printf 'Downloading official Ditto checkpoints from Hugging Face\n'
"$python" -B - "$mode" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path, PurePosixPath
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import requests

repo = "digital-avatar/ditto-talkinghead"
revision = "e4a2f60328ee7c32af585ac4b3cce299e4c8e254"
hub = "https://huggingface.co"
directories = {"ditto_cfg", "ditto_trt_Ampere_Plus"}
if sys.argv[1] != "demo":
    directories.update({"ditto_onnx", "ditto_pytorch"})
listing = requests.get(f"{hub}/api/models/{repo}/tree/{revision}?recursive=true", timeout=30)
listing.raise_for_status()
files = [
    entry for entry in listing.json()
    if entry["type"] == "file"
    and (entry["path"].split("/")[0] in directories or entry["path"] in {"LICENSE", "README.md"})
    and not entry["path"].endswith("/.DS_Store")
]
if directories - {entry["path"].split("/")[0] for entry in files}:
    raise RuntimeError("The official checkpoint listing is incomplete")


def download(entry):
    relative = PurePosixPath(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unexpected checkpoint path: {relative}")
    target = Path("checkpoints") / relative
    size = entry["size"]
    if target.is_file() and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{hub}/{repo}/resolve/{revision}/{quote(str(relative))}"
    digest = sha256()
    with NamedTemporaryFile(dir=target.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            with requests.get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                for chunk in response.iter_content(1024**2):
                    pending.write(chunk)
                    digest.update(chunk)
            pending.close()
            lfs = entry.get("lfs")
            if temporary.stat().st_size != size or (lfs and digest.hexdigest() != lfs["oid"]):
                raise OSError(f"Downloaded checkpoint failed validation: {relative}")
            temporary.replace(target)
            print(f"Downloaded {relative}", flush=True)
        finally:
            temporary.unlink(missing_ok=True)


with ThreadPoolExecutor(max_workers=4) as pool:
    for _ in pool.map(download, files):
        pass
print(f"Official checkpoint files ready: {len(files)}")
PY

if [[ $mode != demo ]]; then
    printf 'Preparing HDTF and evaluation weights\n'
    "$python" -B -m evaluation.prepare_hdtf
    "$python" -B -m evaluation.setup_metrics
    if [[ $mode == full ]]; then
        "$python" -B -m evaluation.download_hdtf_full
    fi
fi

printf 'Setup complete. From the FrameDitto directory, run the Classical demo with:\n'
printf '  PATH="$PWD/classical/.venv/bin:$PATH" classical/.venv/bin/python -m classical demo --out classical/outputs/demo\n'
printf 'For the Ditto Web demo, first change to its directory:\n'
printf '  cd ditto-talkinghead\n'
printf '  source tmp/frameditto/runtime/activate.sh\n'
printf 'Run the Web demo with official weights using:\n'
printf '  .conda-env/bin/python realtime_web.py --profile ditto --host 127.0.0.1 --port 7860\n'
printf 'Open http://localhost:7860/integration/ for the live comparison.\n'
