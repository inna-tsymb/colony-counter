#!/usr/bin/env python3
"""
09_add_hf_and_retrain.py — Add HuggingFace colony-cfu-counting-coco dataset
to the merged training set, then retrain (round 2).

This adds 714 ground-truth annotated images to the existing 18,483.
Uses 80% for train, 10% val, 10% test split of HF data.

Usage:
    python scripts/09_add_hf_and_retrain.py [--skip-train]
"""

import argparse, json, shutil, random
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
HF_DIR = DATA_DIR / "hf_colony_cfu"
YOLO_DIR = DATA_DIR / "hf_colony_cfu_yolo"
MERGED_DIR = DATA_DIR / "merged"


def add_hf_to_merged():
    """Convert HF COCO annotations and add to merged dataset."""
    ann_file = HF_DIR / "train" / "_annotations.coco.json"
    img_src = HF_DIR / "train"

    if not ann_file.exists():
        print("[!] HF dataset not found. Run 08_test_external.py first to download it.")
        return 0

    with open(ann_file) as f:
        coco = json.load(f)

    id2img = {img["id"]: img for img in coco["images"]}
    id2anns = defaultdict(list)
    for ann in coco["annotations"]:
        id2anns[ann["image_id"]].append(ann)

    # Collect all image entries
    entries = []
    for img_id, img_info in id2img.items():
        fname = img_info["file_name"]
        w, h = img_info["width"], img_info["height"]
        src = img_src / fname
        if not src.exists():
            continue

        lines = []
        for ann in id2anns.get(img_id, []):
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            cx = (bx + bw / 2) / w
            cy = (by + bh / 2) / h
            nw = bw / w
            nh = bh / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        entries.append((src, fname, lines))

    # Split 80/10/10
    random.seed(42)
    random.shuffle(entries)
    n = len(entries)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    splits = {
        "train": entries[:n_train],
        "val": entries[n_train:n_train + n_val],
        "test": entries[n_train + n_val:],
    }

    added = 0
    for split_name, split_entries in splits.items():
        img_dst = MERGED_DIR / "images" / split_name
        lbl_dst = MERGED_DIR / "labels" / split_name
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        for src_path, fname, label_lines in split_entries:
            # Prefix to avoid name collisions
            new_name = f"hf_{fname}"
            stem = Path(new_name).stem

            dst_img = img_dst / new_name
            if not dst_img.exists():
                shutil.copy2(src_path, dst_img)

            (lbl_dst / f"{stem}.txt").write_text("\n".join(label_lines))
            added += 1

    print(f"  Added {added} HF images to merged dataset:")
    print(f"    train: {len(splits['train'])}, val: {len(splits['val'])}, test: {len(splits['test'])}")
    return added


def count_split(split: str) -> int:
    d = MERGED_DIR / "images" / split
    if not d.exists():
        return 0
    return len([f for f in d.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])


def train_round2():
    """Fine-tune from round 1 best weights on expanded dataset."""
    from ultralytics import YOLO

    # Find round 1 weights
    r1_best = ROOT / "runs" / "detect" / "colony_counter" / "weights" / "best.pt"
    if not r1_best.exists():
        print(f"[!] Round 1 weights not found at {r1_best}")
        return

    dataset_yaml = ROOT / "dataset.yaml"
    if not dataset_yaml.exists():
        print("[!] dataset.yaml not found")
        return

    print(f"\nStarting round 2 from: {r1_best}")
    model = YOLO(str(r1_best))

    model.train(
        data=str(dataset_yaml),
        epochs=50,
        batch=-1,
        imgsz=640,
        project=str(ROOT / "runs" / "detect"),
        name="colony_counter_v2",

        # Lower LR for fine-tuning
        lr0=0.005,
        lrf=0.01,
        warmup_epochs=2,
        warmup_momentum=0.5,

        # Same augmentations
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        degrees=180.0,
        flipud=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,

        # Regularization
        weight_decay=0.0005,
        dropout=0.1,

        patience=15,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        device=0,
        workers=8,
        exist_ok=True,
    )

    best_v2 = ROOT / "runs" / "detect" / "colony_counter_v2" / "weights" / "best.pt"
    print(f"\n{'='*60}")
    print(f"ROUND 2 COMPLETE")
    print(f"{'='*60}")
    print(f"Best weights: {best_v2}")
    print(f"\nNext: python scripts/08_test_external.py --weights {best_v2}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true", help="Only add data, don't train")
    args = parser.parse_args()

    print("=== Adding HF colony-cfu-counting-coco to training set ===\n")
    added = add_hf_to_merged()

    if added == 0:
        return

    # Show updated dataset stats
    print(f"\n  Updated merged dataset:")
    for split in ["train", "val", "test"]:
        print(f"    {split}: {count_split(split)} images")

    if not args.skip_train:
        print(f"\n{'='*60}")
        print("Starting round 2 training...")
        print(f"{'='*60}")
        train_round2()
    else:
        print("\n--skip-train: data added, training skipped.")
        print("Run manually: python scripts/06_train_v2.py --pretrained runs/detect/colony_counter/weights/best.pt")


if __name__ == "__main__":
    main()