#!/usr/bin/env python3
"""
08_test_external.py — Download & evaluate on the external HuggingFace
colony-cfu-counting-coco dataset (714 images, COCO format).

Usage:
    python scripts/08_test_external.py [--weights PATH] [--hf-token TOKEN]

Requires: pip install huggingface_hub
"""

import argparse, json, shutil, sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "hf_colony_cfu"
YOLO_DIR = ROOT / "data" / "hf_colony_cfu_yolo"

REPO_ID = "rotsl/colony-cfu-counting-coco"


# ── download ────────────────────────────────────────────────────────
def download_dataset(token: str | None = None):
    if (DATA_DIR / "train" / "_annotations.coco.json").exists():
        print(f"  Dataset already at {DATA_DIR}, skipping download.")
        return
    print(f"  Downloading {REPO_ID} from HuggingFace...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
        token=token,
    )
    print(f"  -> Saved to {DATA_DIR}")


# ── COCO → YOLO conversion ─────────────────────────────────────────
def convert_coco_to_yolo():
    ann_file = DATA_DIR / "train" / "_annotations.coco.json"
    img_src = DATA_DIR / "train"

    img_dst = YOLO_DIR / "images" / "test"
    lbl_dst = YOLO_DIR / "labels" / "test"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    with open(ann_file) as f:
        coco = json.load(f)

    # image id -> info
    id2img = {img["id"]: img for img in coco["images"]}

    # image id -> list of annotations
    id2anns = defaultdict(list)
    for ann in coco["annotations"]:
        id2anns[ann["image_id"]].append(ann)

    converted = 0
    for img_id, img_info in id2img.items():
        fname = img_info["file_name"]
        w, h = img_info["width"], img_info["height"]

        src = img_src / fname
        if not src.exists():
            continue

        # copy image
        dst = img_dst / fname
        if not dst.exists():
            shutil.copy2(src, dst)

        # write YOLO labels
        stem = Path(fname).stem
        lines = []
        for ann in id2anns.get(img_id, []):
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]  # COCO: x,y,w,h (top-left)
            cx = (bx + bw / 2) / w
            cy = (by + bh / 2) / h
            nw = bw / w
            nh = bh / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        (lbl_dst / f"{stem}.txt").write_text("\n".join(lines))
        converted += 1

    # dataset.yaml
    yaml_path = YOLO_DIR / "dataset.yaml"
    yaml_path.write_text(
        f"path: {YOLO_DIR}\n"
        f"test: images/test\n"
        f"val: images/test\n"
        f"train: images/test\n"
        f"nc: 1\n"
        f"names: ['colony']\n"
    )
    print(f"  -> Converted {converted} images to YOLO format")
    return converted


# ── evaluate ────────────────────────────────────────────────────────
def evaluate(weights: str):
    from ultralytics import YOLO

    model = YOLO(weights)

    yaml_path = YOLO_DIR / "dataset.yaml"

    print("\n=== YOLO val (mAP metrics) ===")
    metrics = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=640,
        batch=16,
        verbose=True,
        save_json=True,
    )

    map50 = metrics.box.map50
    map50_95 = metrics.box.map

    print(f"\n  mAP50:    {map50:.4f}")
    print(f"  mAP50-95: {map50_95:.4f}")

    # ── Colony counting metrics ─────────────────────────────────────
    print("\n=== Colony counting (count = # detections) ===")

    ann_file = DATA_DIR / "train" / "_annotations.coco.json"
    with open(ann_file) as f:
        coco = json.load(f)

    id2img = {img["id"]: img for img in coco["images"]}
    gt_counts = {}
    for img_info in coco["images"]:
        gt_counts[img_info["file_name"]] = 0
    for ann in coco["annotations"]:
        fname = id2img[ann["image_id"]]["file_name"]
        gt_counts[fname] = gt_counts.get(fname, 0) + 1

    img_dir = YOLO_DIR / "images" / "test"
    image_files = sorted(img_dir.glob("*.*"))

    gt_list, pred_list = [], []
    for img_path in image_files:
        results = model.predict(str(img_path), imgsz=640, conf=0.25, verbose=False)
        pred_count = len(results[0].boxes) if results else 0
        true_count = gt_counts.get(img_path.name, 0)
        gt_list.append(true_count)
        pred_list.append(pred_count)

    gt_arr = np.array(gt_list, dtype=float)
    pred_arr = np.array(pred_list, dtype=float)

    mae = np.mean(np.abs(gt_arr - pred_arr))
    rmse = np.sqrt(np.mean((gt_arr - pred_arr) ** 2))

    # sMAPE
    denom = (np.abs(gt_arr) + np.abs(pred_arr))
    smape = np.mean(2 * np.abs(gt_arr - pred_arr) / np.where(denom == 0, 1, denom)) * 100

    # R²
    ss_res = np.sum((gt_arr - pred_arr) ** 2)
    ss_tot = np.sum((gt_arr - np.mean(gt_arr)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    print(f"  Images:  {len(gt_list)}")
    print(f"  MAE:     {mae:.2f}")
    print(f"  RMSE:    {rmse:.2f}")
    print(f"  sMAPE:   {smape:.1f}%")
    print(f"  R²:      {r2:.4f}")

    # worst 5
    errors = np.abs(gt_arr - pred_arr)
    worst_idx = np.argsort(errors)[::-1][:5]
    print("\n  Worst 5 predictions:")
    for i in worst_idx:
        print(f"    {image_files[i].name}: true={int(gt_arr[i])}, pred={int(pred_arr[i])}, err={int(errors[i])}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "runs/detect/colony_counter/weights/best.pt"))
    parser.add_argument("--hf-token", default=None, help="HuggingFace token (if gated)")
    args = parser.parse_args()

    print("=== External test: colony-cfu-counting-coco (714 images) ===\n")

    print("[1/3] Downloading dataset...")
    download_dataset(args.hf_token)

    print("\n[2/3] Converting COCO → YOLO...")
    convert_coco_to_yolo()

    print("\n[3/3] Evaluating model...")
    evaluate(args.weights)

    print("\n=== Done! ===")


if __name__ == "__main__":
    main()