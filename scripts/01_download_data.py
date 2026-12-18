"""
Download and merge colony counting datasets for YOLOv11 training.

Datasets:
  1. Roboflow — Colony_Counting_and_Detection, Colony Counter, Micro Colonies v12, MICRO COLONY COUNTING (KOA)
  2. ADBC (Figshare) — 369 images, 24 bacterial species, COCO format (doi:10.6084/m9.figshare.22022540.v3)

AGAR full (18k) is handled by fix_agar_and_remerge.py (run it after this script).

Usage:
    python scripts/01_download_data.py                   # download everything
    python scripts/01_download_data.py --skip-roboflow   # skip Roboflow
    python scripts/01_download_data.py --skip-adbc       # skip ADBC/Figshare
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

ROBOFLOW_API_KEY = "WkbVGXfYDfnVboVZv4CU"


# ---------------------------------------------------------------------------
#  COCO → YOLO conversion helper
# ---------------------------------------------------------------------------

def coco_to_yolo(coco_json_path: Path, images_dir: Path, output_labels_dir: Path):
    """
    Convert COCO-format annotations to YOLO format (single class 0 = colony).
    Returns number of images processed.
    """
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    with open(coco_json_path) as f:
        coco = json.load(f)

    # Build lookup: image_id -> (file_name, width, height)
    img_info = {}
    for img in coco["images"]:
        img_info[img["id"]] = (img["file_name"], img["width"], img["height"])

    # Group annotations by image_id
    anns_by_img = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        anns_by_img.setdefault(img_id, []).append(ann)

    count = 0
    for img_id, (fname, w, h) in img_info.items():
        stem = Path(fname).stem
        lines = []
        for ann in anns_by_img.get(img_id, []):
            bbox = ann["bbox"]  # [x, y, width, height] in pixels
            x_center = (bbox[0] + bbox[2] / 2) / w
            y_center = (bbox[1] + bbox[3] / 2) / h
            bw = bbox[2] / w
            bh = bbox[3] / h
            # Clamp to [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            bw = max(0, min(1, bw))
            bh = max(0, min(1, bh))
            lines.append(f"0 {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

        lbl_path = output_labels_dir / f"{stem}.txt"
        with open(lbl_path, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        count += 1

    return count


# ---------------------------------------------------------------------------
#  Roboflow datasets
# ---------------------------------------------------------------------------

def download_roboflow_datasets(api_key: str):
    """Download colony counting datasets from Roboflow Universe."""
    try:
        from roboflow import Roboflow
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "roboflow"])
        from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)

    datasets = [
        ("brightanimworkspace", "colony_counting_and_detection", 1, "roboflow_ccd",
         "Colony_Counting_and_Detection (369 imgs, 5 species)"),
        ("colony-count", "colony-counter-0ltmm", 2, "roboflow_cc",
         "Colony Counter"),
        ("k-qght5", "micro-colonies", 12, "roboflow_micro",
         "Micro Colonies v12 (final)"),
        ("koa-pcc5d", "micro-colony-counting", 1, "roboflow_koa",
         "MICRO COLONY COUNTING (KOA)"),
    ]

    for workspace, project_name, version, folder, desc in datasets:
        print(f"\n=== Downloading {desc} ===")
        try:
            project = rf.workspace(workspace).project(project_name)
            ds = project.version(version).download("yolov8", location=str(DATA_DIR / folder))
            print(f"  -> Saved to {ds.location}")
        except Exception as e:
            print(f"  [!] Could not download: {e}")


# ---------------------------------------------------------------------------
#  AGAR dataset
# ---------------------------------------------------------------------------

def setup_agar_full():
    """
    Check if the full AGAR dataset tar exists in data/ and extract + convert it.
    The user downloads the ~31 GB tar manually from agar.neurosys.com.
    Expected: data/agar_dataset.tar (or already extracted data/agar_full/)
    """
    full_dir = DATA_DIR / "agar_full"
    tar_path = DATA_DIR / "agar_dataset.tar"

    if full_dir.exists() and any(full_dir.rglob("*.jpg")) :
        print("\n=== AGAR full dataset already extracted ===")
        _convert_agar_to_yolo(full_dir)
        return True

    if tar_path.exists():
        print(f"\n=== Extracting AGAR full dataset ({tar_path}) ===")
        import tarfile
        full_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(full_dir)
        print(f"  -> Extracted to {full_dir}")
        _convert_agar_to_yolo(full_dir)
        return True

    # Also check for .tar.gz
    tar_gz = DATA_DIR / "agar_dataset.tar.gz"
    if tar_gz.exists():
        print(f"\n=== Extracting AGAR full dataset ({tar_gz}) ===")
        import tarfile
        full_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_gz, "r:gz") as tf:
            tf.extractall(full_dir)
        print(f"  -> Extracted to {full_dir}")
        _convert_agar_to_yolo(full_dir)
        return True

    return False


def download_agar_demo():
    """Download the free AGAR demo sample and convert annotations to YOLO."""
    # First check if full dataset is available
    if setup_agar_full():
        return

    demo_dir = DATA_DIR / "agar_demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    zip_path = demo_dir / "AGAR_demo.zip"

    url = "https://api.data.neurosys.com:4443/agar-public/AGAR_demo.zip"
    print(f"\n=== AGAR full not found, downloading demo from {url} ===")
    try:
        urllib.request.urlretrieve(url, zip_path)
        print(f"  -> Downloaded to {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(demo_dir)
        print(f"  -> Extracted to {demo_dir}")

        # Convert AGAR JSON annotations to YOLO if present
        _convert_agar_to_yolo(demo_dir)

    except Exception as e:
        print(f"  [!] Download failed: {e}")
        print("  You can manually register and download from https://agar.neurosys.com/")
        print("  Or try the TIB repository: https://doi.org/10.57702/vb7bkik4")


def _convert_agar_to_yolo(agar_dir: Path):
    """
    Convert AGAR per-image JSON annotations to YOLO format.

    AGAR format: each image NNNN.jpg has a matching NNNN.json with:
      { "labels": [ {"x": px, "y": px, "width": px, "height": px, ...}, ... ],
        "colonies_number": N, ... }
    x,y are top-left corner coordinates in pixels.
    """
    from PIL import Image

    # Find the directory containing the images + per-image JSONs
    # Could be agar_dir itself or a subdirectory like AGAR_dataset/dataset/
    dataset_dir = None
    for candidate in [agar_dir, *agar_dir.rglob("dataset")]:
        if candidate.is_dir() and any(candidate.glob("*.json")):
            dataset_dir = candidate
            break

    if dataset_dir is None:
        # Try any dir with JSONs
        json_files = list(agar_dir.rglob("*.json"))
        if json_files:
            dataset_dir = json_files[0].parent
        else:
            print("  [i] No JSON annotations found in AGAR — skipping conversion")
            return

    labels_dir = dataset_dir / "labels"
    if labels_dir.exists() and len(list(labels_dir.glob("*.txt"))) > 100:
        print(f"  [i] AGAR labels already converted ({labels_dir})")
        return

    labels_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(dataset_dir.glob("*.json"))
    count = 0
    skipped = 0

    for jf in json_files:
        try:
            with open(jf) as f:
                data = json.load(f)
        except Exception:
            skipped += 1
            continue

        # Skip non-annotation JSONs (no "labels" key)
        if not isinstance(data, dict) or "labels" not in data:
            skipped += 1
            continue

        stem = jf.stem
        img_path = dataset_dir / f"{stem}.jpg"
        if not img_path.exists():
            img_path = dataset_dir / f"{stem}.png"
        if not img_path.exists():
            skipped += 1
            continue

        # Get image dimensions
        with Image.open(img_path) as im:
            w, h = im.size

        lines = []
        for bb in data["labels"]:
            x = bb.get("x", 0)
            y = bb.get("y", 0)
            bw = bb.get("width", 0)
            bh = bb.get("height", 0)
            # Convert to YOLO: center_x, center_y, width, height (normalized)
            xc = (x + bw / 2) / w
            yc = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h
            # Clamp
            xc = max(0, min(1, xc))
            yc = max(0, min(1, yc))
            nw = max(0, min(1, nw))
            nh = max(0, min(1, nh))
            lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        with open(labels_dir / f"{stem}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        count += 1

    print(f"  -> Converted {count} AGAR images to YOLO format (skipped {skipped})")
    print(f"     Labels dir: {labels_dir}")


# ---------------------------------------------------------------------------
#  ADBC (Veterinary colony dataset) from Figshare
# ---------------------------------------------------------------------------

def download_adbc_figshare():
    """
    Download the ADBC dataset from Figshare.
    DOI: 10.6084/m9.figshare.22022540.v3
    369 images, 24 bacterial species, 56,865 annotated colonies (COCO format).
    """
    adbc_dir = DATA_DIR / "adbc"
    adbc_dir.mkdir(parents=True, exist_ok=True)

    # Figshare API to get download links
    figshare_api = "https://api.figshare.com/v2/articles/22022540"
    print(f"\n=== Downloading ADBC dataset from Figshare ===")
    print(f"  DOI: 10.6084/m9.figshare.22022540.v3")

    try:
        req = urllib.request.Request(figshare_api)
        with urllib.request.urlopen(req) as resp:
            article = json.loads(resp.read().decode())

        files = article.get("files", [])
        if not files:
            print("  [!] No files found via Figshare API, trying direct download...")
            _download_adbc_direct(adbc_dir)
            return

        print(f"  Found {len(files)} files on Figshare:")
        for finfo in files:
            fname = finfo["name"]
            furl = finfo["download_url"]
            fsize_mb = finfo.get("size", 0) / (1024 * 1024)
            print(f"    - {fname} ({fsize_mb:.1f} MB)")

            dest = adbc_dir / fname
            if dest.exists():
                print(f"      [skip] already exists")
                continue

            print(f"      Downloading...")
            urllib.request.urlretrieve(furl, dest)

            # Extract zip files
            if fname.endswith(".zip"):
                print(f"      Extracting...")
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(adbc_dir)

        # Convert COCO annotations to YOLO
        _convert_adbc_to_yolo(adbc_dir)

    except Exception as e:
        print(f"  [!] Figshare API failed: {e}")
        print("  Trying direct download...")
        _download_adbc_direct(adbc_dir)


def _download_adbc_direct(adbc_dir: Path):
    """Fallback: direct download via ndownloader."""
    url = "https://ndownloader.figshare.com/articles/22022540/versions/3"
    dest = adbc_dir / "adbc_all.zip"
    print(f"  Downloading from {url}...")
    try:
        urllib.request.urlretrieve(url, dest)
        with zipfile.ZipFile(dest, "r") as zf:
            zf.extractall(adbc_dir)
        print(f"  -> Extracted to {adbc_dir}")
        _convert_adbc_to_yolo(adbc_dir)
    except Exception as e:
        print(f"  [!] Direct download failed: {e}")
        print("  Please download manually from: https://doi.org/10.6084/m9.figshare.22022540.v3")


def _convert_adbc_to_yolo(adbc_dir: Path):
    """Find COCO JSON in extracted ADBC data and convert to YOLO."""
    # Search for COCO annotation files
    json_files = list(adbc_dir.rglob("*.json"))
    converted = False
    for jf in json_files:
        try:
            with open(jf) as f:
                data = json.load(f)
            if isinstance(data, dict) and "images" in data and "annotations" in data:
                # Determine where images are relative to the JSON
                # Try the JSON's parent directory first
                images_dir = jf.parent
                labels_dir = adbc_dir / "labels_yolo"
                n = coco_to_yolo(jf, images_dir, labels_dir)
                print(f"  -> Converted {n} ADBC images (from {jf.name}) to YOLO format")
                converted = True
        except Exception as e:
            print(f"  [i] Skipping {jf.name}: {e}")

    if not converted:
        print("  [!] No COCO annotations found in ADBC download")
        print("  Note: Roboflow Colony_Counting_and_Detection may be the same dataset in YOLO format")


# ---------------------------------------------------------------------------
#  Merge all datasets into unified YOLO format
# ---------------------------------------------------------------------------

def merge_datasets():
    """
    Merge all downloaded datasets into one unified dataset.
    Roboflow datasets come in YOLOv8 format with train/valid/test splits.
    AGAR and ADBC are converted to YOLO labels separately.
    All classes are remapped to single class 0 = colony.
    """
    merged = DATA_DIR / "merged"
    for split in ("train", "valid", "test"):
        (merged / split / "images").mkdir(parents=True, exist_ok=True)
        (merged / split / "labels").mkdir(parents=True, exist_ok=True)

    img_count = 0

    # --- 1. Roboflow datasets (already in YOLO format with splits) ---
    roboflow_dirs = [
        DATA_DIR / "roboflow_ccd",
        DATA_DIR / "roboflow_cc",
        DATA_DIR / "roboflow_micro",
        DATA_DIR / "roboflow_koa",
    ]

    for ds_dir in roboflow_dirs:
        if not ds_dir.exists():
            continue
        ds_name = ds_dir.name
        for split in ("train", "valid", "test"):
            img_dir = ds_dir / split / "images"
            lbl_dir = ds_dir / split / "labels"
            if not img_dir.exists():
                continue
            for img_file in img_dir.iterdir():
                if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                    continue
                new_name = f"{ds_name}_{img_file.name}"
                shutil.copy2(img_file, merged / split / "images" / new_name)

                lbl_file = lbl_dir / (img_file.stem + ".txt")
                if lbl_file.exists():
                    with open(lbl_file) as f:
                        lines = f.readlines()
                    remapped = []
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            parts[0] = "0"
                            remapped.append(" ".join(parts))
                    with open(merged / split / "labels" / f"{ds_name}_{img_file.stem}.txt", "w") as f:
                        f.write("\n".join(remapped) + ("\n" if remapped else ""))

                img_count += 1

    # --- 2. ADBC / Figshare ---
    img_count += _merge_flat_dataset("adbc", merged)

    # Write dataset.yaml
    yaml_path = ROOT / "dataset.yaml"
    yaml_path.write_text(
        f"path: {merged}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"test: test/images\n"
        f"\n"
        f"names:\n"
        f"  0: colony\n"
    )
    print(f"\n=== Merged dataset: {img_count} images total ===")
    print(f"  -> Config: {yaml_path}")

    for split in ("train", "valid", "test"):
        n = len(list((merged / split / "images").glob("*")))
        print(f"  {split}: {n} images")


def _merge_flat_dataset(ds_name: str, merged: Path) -> int:
    """
    Merge a flat (non-split) dataset into the merged dir with 80/10/10 split.
    Looks for images + YOLO labels in the dataset directory.
    """
    ds_dir = DATA_DIR / ds_name
    if not ds_dir.exists():
        return 0

    # Find all images recursively
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    all_images = []
    for f in ds_dir.rglob("*"):
        if f.suffix.lower() in image_exts and "labels" not in str(f):
            all_images.append(f)

    if not all_images:
        return 0

    # Find labels directories (recursively, including nested ones)
    labels_dirs = sorted(
        [d for d in ds_dir.rglob("*") if d.is_dir() and "label" in d.name.lower()],
        key=lambda d: len(d.parts),  # prefer shallower dirs
    )
    if not labels_dirs:
        labels_dirs = [ds_dir]  # labels might be next to images

    # Match images with labels
    pairs = []
    for img_path in all_images:
        stem = img_path.stem
        lbl_path = None
        for ld in labels_dirs:
            candidate = ld / f"{stem}.txt"
            if candidate.exists():
                lbl_path = candidate
                break
        if lbl_path is not None:
            pairs.append((img_path, lbl_path))

    if not pairs:
        print(f"  [i] {ds_name}: found {len(all_images)} images but no matching labels")
        return 0

    # Split 80/10/10
    import random
    random.seed(42)
    random.shuffle(pairs)
    n = len(pairs)
    n_train = int(0.8 * n)
    n_valid = int(0.1 * n)
    splits = (
        [("train", pairs[:n_train])] +
        [("valid", pairs[n_train:n_train + n_valid])] +
        [("test", pairs[n_train + n_valid:])]
    )

    count = 0
    for split, split_pairs in splits:
        for img_path, lbl_path in split_pairs:
            new_name = f"{ds_name}_{img_path.name}"
            # Ensure unique name (avoid overwrite)
            dest_img = merged / split / "images" / new_name
            dest_lbl = merged / split / "labels" / f"{ds_name}_{img_path.stem}.txt"

            shutil.copy2(img_path, dest_img)
            # Copy label, remap classes to 0
            with open(lbl_path) as f:
                lines = f.readlines()
            remapped = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    parts[0] = "0"
                    remapped.append(" ".join(parts))
            with open(dest_lbl, "w") as f:
                f.write("\n".join(remapped) + ("\n" if remapped else ""))
            count += 1

    print(f"  -> {ds_name}: merged {count} images (train/valid/test)")
    return count


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Download colony counting datasets")
    parser.add_argument("--roboflow-key", type=str, default=ROBOFLOW_API_KEY,
                        help="Roboflow API key (default: built-in)")
    parser.add_argument("--skip-roboflow", action="store_true", help="Skip Roboflow datasets")
    parser.add_argument("--skip-adbc", action="store_true", help="Skip ADBC/Figshare dataset")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Download all datasets
    if not args.skip_roboflow:
        download_roboflow_datasets(args.roboflow_key)

    if not args.skip_adbc:
        download_adbc_figshare()

    # Merge everything
    merge_datasets()

    print("\n=== Done! ===")
    print("Next step: python scripts/02_train.py")


if __name__ == "__main__":
    main()