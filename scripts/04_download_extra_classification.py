"""
Download extra classification datasets (no bounding boxes) for:
  - Pseudo-labeling with a trained YOLO model
  - Domain diversity validation

Datasets:
  1. Mendeley — 14,802 images of 4 bacterial strains on BHI & MacConkey agar
     DOI: 10.17632/v54x8jdx5x.1
  2. Mendeley — 7,365 images of E.coli & K.pneumoniae on MacConkey agar
     DOI: 10.17632/kx6gz3wmcf

Usage:
    python scripts/04_download_extra_classification.py
"""

import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EXTRA_DIR = DATA_DIR / "extra_classification"


def download_mendeley_4strains():
    """
    Mendeley dataset: 4 bacterial strains (E.coli, K.pneumoniae, P.aeruginosa, S.aureus)
    on Brain-Heart-Infusion agar + P.aeruginosa on MacConkey agar.
    ~14,800 images, controlled + uncontrolled conditions.
    DOI: 10.17632/v54x8jdx5x.1
    """
    dest_dir = EXTRA_DIR / "mendeley_4strains"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Mendeley public datasets can be downloaded via their API
    url = "https://data.mendeley.com/public-files/datasets/v54x8jdx5x/files/3f7b0e54-a812-4a2a-9e0e-7a4b0eb68ed5/file_downloaded"
    zip_path = dest_dir / "dataset.zip"

    if zip_path.exists() or any(dest_dir.rglob("*.jpg")) or any(dest_dir.rglob("*.png")):
        print("  [skip] Mendeley 4-strains already downloaded")
        return

    print("\n=== Downloading Mendeley 4-strains dataset ===")
    print("  DOI: 10.17632/v54x8jdx5x.1")
    print("  If direct download fails, download manually from:")
    print("  https://data.mendeley.com/datasets/v54x8jdx5x/1")

    try:
        # Try direct API download
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "Mozilla/5.0")
        with urllib.request.urlopen(req, timeout=30) as resp:
            with open(zip_path, "wb") as f:
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
        print(f"  -> Downloaded to {zip_path}")

        if zip_path.stat().st_size > 1000:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(dest_dir)
            print(f"  -> Extracted to {dest_dir}")
        else:
            print("  [!] Downloaded file too small — may need manual download")
    except Exception as e:
        print(f"  [!] Direct download failed: {e}")
        print("  Trying alternative method with mendeley_data package...")
        _try_mendeley_pip(dest_dir, "v54x8jdx5x")


def download_mendeley_2strains():
    """
    Mendeley dataset: E.coli & K.pneumoniae on MacConkey agar.
    ~7,365 images.
    DOI: 10.17632/kx6gz3wmcf
    """
    dest_dir = EXTRA_DIR / "mendeley_2strains"
    dest_dir.mkdir(parents=True, exist_ok=True)

    if any(dest_dir.rglob("*.jpg")) or any(dest_dir.rglob("*.png")):
        print("  [skip] Mendeley 2-strains already downloaded")
        return

    print("\n=== Downloading Mendeley 2-strains dataset ===")
    print("  DOI: 10.17632/kx6gz3wmcf")
    print("  If direct download fails, download manually from:")
    print("  https://data.mendeley.com/datasets/kx6gz3wmcf")

    url = "https://data.mendeley.com/public-files/datasets/kx6gz3wmcf/files/dataset.zip/file_downloaded"
    zip_path = dest_dir / "dataset.zip"

    try:
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "Mozilla/5.0")
        with urllib.request.urlopen(req, timeout=30) as resp:
            with open(zip_path, "wb") as f:
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)

        if zip_path.stat().st_size > 1000:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(dest_dir)
            print(f"  -> Extracted to {dest_dir}")
        else:
            print("  [!] File too small — may need manual download")
    except Exception as e:
        print(f"  [!] Download failed: {e}")
        _try_mendeley_pip(dest_dir, "kx6gz3wmcf")


def _try_mendeley_pip(dest_dir: Path, dataset_id: str):
    """Fallback: try downloading via mendeley API or just print instructions."""
    print(f"\n  Manual download instructions:")
    print(f"  1. Go to https://data.mendeley.com/datasets/{dataset_id}")
    print(f"  2. Click 'Download All' or download individual files")
    print(f"  3. Extract to: {dest_dir}")


def count_images(directory: Path) -> int:
    """Count image files recursively."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sum(1 for f in directory.rglob("*") if f.suffix.lower() in exts)


def main():
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)

    download_mendeley_4strains()
    download_mendeley_2strains()

    # Summary
    print("\n=== Extra classification datasets summary ===")
    for d in EXTRA_DIR.iterdir():
        if d.is_dir():
            n = count_images(d)
            print(f"  {d.name}: {n} images")

    total = count_images(EXTRA_DIR)
    print(f"\n  Total extra images: {total}")
    print("\nNext: train YOLO on main dataset, then run pseudo-labeling:")
    print("  python scripts/05_pseudo_label.py --model runs/detect/train/weights/best.pt")


if __name__ == "__main__":
    main()
