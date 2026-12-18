#!/usr/bin/env python3
"""
Fix: convert AGAR full dataset to YOLO format and re-merge everything.
Run from project root: python scripts/fix_agar_and_remerge.py
"""

import json
import shutil
import random
from pathlib import Path
from PIL import Image

DATA_DIR = Path("data")
MERGED_DIR = DATA_DIR / "merged"


def find_agar_dataset_dir():
    """Find the directory with AGAR images and JSONs."""
    agar_root = DATA_DIR / "agar_full"
    if not agar_root.exists():
        print(f"[!] {agar_root} does not exist")
        return None

    # Look for the 'dataset' subdirectory that contains .jpg and .json files
    # Known structure: agar_full/AGAR_dataset/dataset/NNNN.jpg + NNNN.json
    for d in agar_root.rglob("*"):
        if d.is_dir() and d.name == "dataset":
            jpgs = list(d.glob("*.jpg"))
            jsons = list(d.glob("*.json"))
            if jpgs and jsons:
                print(f"  Found AGAR dataset dir: {d}")
                print(f"    {len(jpgs)} JPGs, {len(jsons)} JSONs")
                return d

    # Fallback: search for any directory with many .jpg + .json pairs
    for d in sorted(agar_root.rglob("*")):
        if d.is_dir():
            jpgs = list(d.glob("*.jpg"))
            jsons = list(d.glob("*.json"))
            if len(jpgs) > 100 and len(jsons) > 100:
                print(f"  Found AGAR dataset dir (fallback): {d}")
                print(f"    {len(jpgs)} JPGs, {len(jsons)} JSONs")
                return d

    print("[!] Could not find AGAR dataset directory with images and annotations")
    return None


def convert_agar_to_yolo(dataset_dir: Path):
    """
    Convert AGAR per-image JSON annotations to YOLO format.

    AGAR JSON format (per image, e.g. 0001.json):
    {
        "labels": [
            {"x": px, "y": px, "width": px, "height": px, "class": "species", "id": N},
            ...
        ],
        "colonies_number": N,
        "sample_id": N
    }

    YOLO format: class_id cx cy w h (all normalized 0-1)
    """
    labels_dir = dataset_dir / "labels"
    labels_dir.mkdir(exist_ok=True)

    json_files = sorted(dataset_dir.glob("*.json"))
    converted = 0
    skipped = 0
    empty = 0

    print(f"\n  Converting {len(json_files)} AGAR JSONs to YOLO format...")

    for jf in json_files:
        stem = jf.stem
        img_path = dataset_dir / f"{stem}.jpg"
        if not img_path.exists():
            # Try other extensions
            for ext in [".png", ".jpeg", ".tif", ".bmp"]:
                alt = dataset_dir / f"{stem}{ext}"
                if alt.exists():
                    img_path = alt
                    break
            else:
                skipped += 1
                continue

        try:
            with open(jf) as f:
                ann = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            skipped += 1
            continue

        labels = ann.get("labels", [])
        if not labels:
            # Write empty label file (background image)
            (labels_dir / f"{stem}.txt").write_text("")
            empty += 1
            continue

        # Get image dimensions
        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size
        except Exception:
            skipped += 1
            continue

        yolo_lines = []
        for lab in labels:
            # AGAR gives x, y (top-left corner), width, height in pixels
            x = lab.get("x", 0)
            y = lab.get("y", 0)
            w = lab.get("width", 0)
            h = lab.get("height", 0)

            if w <= 0 or h <= 0:
                continue

            # Convert to YOLO: center_x, center_y, width, height (normalized)
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h

            # Clamp to [0, 1]
            cx = max(0, min(1, cx))
            cy = max(0, min(1, cy))
            nw = max(0, min(1, nw))
            nh = max(0, min(1, nh))

            # Class 0 = colony (single class)
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        out_path = labels_dir / f"{stem}.txt"
        out_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))
        converted += 1

    print(f"  -> Converted: {converted}, empty (no colonies): {empty}, skipped: {skipped}")
    return labels_dir


def merge_all_datasets():
    """Merge all available datasets into data/merged/."""
    # Clean merged directory
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)

    for split in ["train", "val", "test"]:
        (MERGED_DIR / "images" / split).mkdir(parents=True)
        (MERGED_DIR / "labels" / split).mkdir(parents=True)

    datasets = []

    # 1. Roboflow datasets (already in YOLO format with train/valid/test splits)
    for rf_name in ["roboflow_ccd", "roboflow_cc", "roboflow_micro"]:
        rf_dir = DATA_DIR / rf_name
        if not rf_dir.exists():
            continue
        # Check for train/valid/test structure
        has_split = False
        for split_name, out_split in [("train", "train"), ("valid", "val"), ("test", "test")]:
            img_dir = rf_dir / split_name / "images"
            lbl_dir = rf_dir / split_name / "labels"
            if img_dir.exists() and lbl_dir.exists():
                has_split = True
                imgs = list(img_dir.glob("*.[jJ][pP][gG]")) + list(img_dir.glob("*.[pP][nN][gG]"))
                for img in imgs:
                    lbl = lbl_dir / f"{img.stem}.txt"
                    if lbl.exists():
                        dst_img = MERGED_DIR / "images" / out_split / f"{rf_name}_{img.name}"
                        dst_lbl = MERGED_DIR / "labels" / out_split / f"{rf_name}_{img.stem}.txt"
                        shutil.copy2(img, dst_img)
                        # Remap all classes to 0 (colony)
                        lines = lbl.read_text().strip().split("\n")
                        remapped = []
                        for line in lines:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                remapped.append(f"0 {' '.join(parts[1:5])}")
                        dst_lbl.write_text("\n".join(remapped) + ("\n" if remapped else ""))
        if has_split:
            datasets.append(rf_name)

    # 2. Flat datasets (AGAR, ADBC) — need auto-split 80/10/10
    flat_datasets = []

    # AGAR full
    agar_dataset_dir = find_agar_dataset_dir()
    if agar_dataset_dir:
        labels_dir = agar_dataset_dir / "labels"
        if labels_dir.exists() and list(labels_dir.glob("*.txt")):
            flat_datasets.append(("agar_full", agar_dataset_dir, labels_dir))
    else:
        # Try AGAR demo
        agar_demo = DATA_DIR / "agar_demo"
        if agar_demo.exists():
            # Find labels dir recursively
            for d in agar_demo.rglob("*"):
                if d.is_dir() and "label" in d.name.lower():
                    if list(d.glob("*.txt")):
                        # Find corresponding images dir
                        img_dir = d.parent
                        flat_datasets.append(("agar_demo", img_dir, d))
                        break

    # ADBC
    adbc_dir = DATA_DIR / "adbc"
    if adbc_dir.exists():
        # Look for labels directory
        for d in adbc_dir.rglob("*"):
            if d.is_dir() and "label" in d.name.lower():
                if list(d.glob("*.txt")):
                    # Images are in the parent or alongside
                    img_dir = adbc_dir
                    flat_datasets.append(("adbc", img_dir, d))
                    break

    for ds_name, img_dir, lbl_dir in flat_datasets:
        # Collect image-label pairs
        label_files = list(lbl_dir.glob("*.txt"))
        pairs = []
        for lf in label_files:
            stem = lf.stem
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif"]:
                candidate = img_dir / f"{stem}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break
            if img_path:
                pairs.append((img_path, lf))

        if not pairs:
            print(f"  [!] {ds_name}: no image-label pairs found")
            continue

        # Shuffle and split 80/10/10
        random.seed(42)
        random.shuffle(pairs)
        n = len(pairs)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)

        splits = {
            "train": pairs[:n_train],
            "val": pairs[n_train:n_train + n_val],
            "test": pairs[n_train + n_val:],
        }

        total = 0
        for split, split_pairs in splits.items():
            for img_path, lbl_path in split_pairs:
                dst_img = MERGED_DIR / "images" / split / f"{ds_name}_{img_path.name}"
                dst_lbl = MERGED_DIR / "labels" / split / f"{ds_name}_{lbl_path.stem}.txt"
                shutil.copy2(img_path, dst_img)
                # Remap classes to 0
                lines = lbl_path.read_text().strip().split("\n")
                remapped = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        remapped.append(f"0 {' '.join(parts[1:5])}")
                dst_lbl.write_text("\n".join(remapped) + ("\n" if remapped else ""))
                total += 1

        datasets.append(ds_name)
        print(f"  -> {ds_name}: merged {total} images "
              f"(train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])})")

    # Write dataset.yaml
    yaml_path = DATA_DIR.parent / "dataset.yaml"
    yaml_content = f"""path: {MERGED_DIR.resolve()}
train: images/train
val: images/val
test: images/test

names:
  0: colony
"""
    yaml_path.write_text(yaml_content)

    # Count totals
    total_train = len(list((MERGED_DIR / "images" / "train").glob("*")))
    total_val = len(list((MERGED_DIR / "images" / "val").glob("*")))
    total_test = len(list((MERGED_DIR / "images" / "test").glob("*")))
    total = total_train + total_val + total_test

    print(f"\n=== Merged dataset: {total} images total ===")
    print(f"  -> Config: {yaml_path.resolve()}")
    print(f"  train: {total_train} images")
    print(f"  valid: {total_val} images")
    print(f"  test: {total_test} images")
    print(f"  Sources: {', '.join(datasets)}")

    return total


if __name__ == "__main__":
    print("=== AGAR Full Dataset Conversion ===")
    dataset_dir = find_agar_dataset_dir()

    if dataset_dir is None:
        print("[!] AGAR full not found. Expected at data/agar_full/")
        print("    Will proceed with merge using whatever is available.")
    else:
        labels_dir = dataset_dir / "labels"
        existing_labels = list(labels_dir.glob("*.txt")) if labels_dir.exists() else []
        if len(existing_labels) > 1000:
            print(f"  Labels already exist ({len(existing_labels)} files). Skipping conversion.")
        else:
            convert_agar_to_yolo(dataset_dir)

    print("\n=== Re-merging all datasets ===")
    merge_all_datasets()
    print("\n=== Done! Next: python scripts/02_train.py ===")
