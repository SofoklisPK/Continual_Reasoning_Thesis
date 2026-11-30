"""Download and extract the ViSudo-PC datasets used in thesis Chapter 6.

Source: LINQS, https://linqs-data.soe.ucsc.edu/public/datasets/ViSudo-PC/v01/
The archive member names contain '::', which is not a legal path character on Windows, so
every member is extracted with '::' replaced by '__' (on every OS, so the relative roots in
HELIX/run_ch6.py are the same everywhere).

Usage (from the repository root):
    python -m HELIX.data.download sample             # 200-puzzle sample set (~2.5 MB)
    python -m HELIX.data.download mnist4             # official 4x4 MNIST splits (~760 MB zip)
    python -m HELIX.data.download fmnist4 transfer4  # transfer experiment targets
"""

import os
import sys
import zipfile
from pathlib import Path

import requests

VISUDO_BASE_URL = "https://linqs-data.soe.ucsc.edu/public/datasets/ViSudo-PC/v01/"

# name -> (archive on the LINQS server, local directory)
DATASETS = {
    "sample": ("sample_4x4.zip", "HELIX/data/visudo_4x4_mnist"),
    "mnist4": ("ViSudo-PC_dimension::4_datasets::mnist_strategy::simple.zip",
               "HELIX/data/visudo_4x4_mnist_full"),
    "fmnist4": ("ViSudo-PC_dimension::4_datasets::fmnist_strategy::simple.zip",
                "HELIX/data/visudo_4x4_fmnist"),
    "transfer4": ("ViSudo-PC_dimension::4_datasets::mnist_strategy::transfer.zip",
                  "HELIX/data/visudo_4x4_mnist_transfer"),
}


def safe(name: str) -> str:
    return name.replace("::", "__").replace(":", "__")


def download_file(url: str, dest_path: Path, chunk_size: int = 1 << 20) -> None:
    response = requests.get(url, stream=True, timeout=300)
    response.raise_for_status()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    total = int(response.headers.get("Content-Length", 0))
    downloaded = 0
    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                print(f"\r  {downloaded / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
    print()


def extract(zip_path: Path, target: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            out = target / safe(member)
            if member.endswith("/"):
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(out, "wb") as dst:
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    dst.write(buf)


def find_split_dir(extract_dir: Path) -> Path:
    """Return the first directory that holds ViSudo puzzle files."""
    for dirpath, _dirnames, filenames in os.walk(extract_dir):
        if any(f.endswith("_puzzle_pixels.txt") for f in filenames):
            return Path(dirpath)
    raise FileNotFoundError(f"No *_puzzle_pixels.txt found under {extract_dir}")


def fetch(name: str) -> Path:
    archive, local_dir = DATASETS[name]
    target = Path(local_dir)
    marker = target / ".download_complete"
    if marker.exists():
        return find_split_dir(target)
    target.mkdir(parents=True, exist_ok=True)
    zip_path = target / safe(archive)
    print(f"Downloading {name} from {VISUDO_BASE_URL + archive}")
    download_file(VISUDO_BASE_URL + archive, zip_path)
    print("Extracting...")
    extract(zip_path, target)
    zip_path.unlink()
    marker.touch()
    split_dir = find_split_dir(target)
    print(f"{name} ready, first split at {split_dir}")
    return split_dir


if __name__ == "__main__":
    names = sys.argv[1:] or ["sample"]
    for n in names:
        if n not in DATASETS:
            sys.exit(f"unknown dataset {n!r}; choose from {sorted(DATASETS)}")
        fetch(n)
