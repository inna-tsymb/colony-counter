"""
Pseudo-labeling: use a trained YOLO model to generate bounding box annotations
for classification-only datasets (no ground truth bboxes).

Pipeline:
  1. Load trained YOLO model (from step 02_train.py)
  2. Run inference on extra classification images
  3. Filter predictions by confidence threshold
  4. Save as YOLO-format labels
  5. Add high-confidence pseudo-labeled images to training set

Usage:
    python scripts/05_pseudo_label.py --model runs/detect/train/weights/best.pt
    python scripts/05_pseudo_label.py --model best.pt --conf 0.6  # lower threshold
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EXTRA_DIR = DATA_DIR / "extra_classification"
PSEUDO_DIR = DATA_DIR / "pseudo_labeled"


def pseudo_label_dataset(
    model,
    source_dir: Path,
    output_dir: Path,
    conf_threshold: float = 0.7,
    iou_threshold: float = 0.45,
    img_size: int = 640,
    batch_size: int = 16,
):
    """
    Run YOLO inference on images and save high-confidence predictions as YOLO labels.
    Returns (n_images_processed, n_images_kept, n_total_detections).
    """
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    all_images = sorted(
        f for f in source_dir.rglob("*") if f.suffix.lower() in image_exts
    )

    if not all_images:
        print(f"  No images found in {source_dir}")
        return 0, 0, 0

    img_out = output_dir / "images"
    lbl_out = output_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n_processed = 0
    n_kept = 0
    n_detections = 0

    # Process in batches
    for i in range(0, len(all_images), batch_size):
        batch_paths = all_images[i : i + batch_size]
        batch_strs = [str(p) for p in batch_paths]

        results = model.predict(
            source=batch_strs,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=img_size,
            verbose=False,
            device=0,
        )

        for img_path, result in zip(batch_paths, results):
            n_processed += 1
            boxes = result.boxes

            if boxes is None or len(boxes) == 0:
                continue

            # Filter: keep only images where ALL detections are above threshold
            confs = boxes.conf.cpu().numpy()
            if confs.min() < conf_threshold * 0.8:
                # Skip images with any low-confidence detections (noisy)
                continue

            # Additional filter: skip images with suspiciously many detections
            # (likely false positives on non-colony images)
            if len(boxes) > 500:
                continue

            # Also skip images with 0 detections (already handled above)
            # and images where detections cover >90% of image area (likely FP)
            xywhn = boxes.xywhn.cpu().numpy()
            total_area = sum(xywhn[:, 2] * xywhn[:, 3])
            if total_area > 0.9:
                continue

            # Save YOLO labels
            lines = []
            for box in xywhn:
                x_center, y_center, w, h = box[:4]
                lines.append(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

            # Copy image and save label
            stem = f"pseudo_{img_path.parent.name}_{img_path.stem}"
            suffix = img_path.suffix
            shutil.copy2(img_path, img_out / f"{stem}{suffix}")
            with open(lbl_out / f"{stem}.txt", "w") as f:
                f.write("\n".join(lines) + "\n")

            n_kept += 1
            n_detections += len(lines)

        # Progress
        if n_processed % 500 == 0:
            print(f"    Processed {n_processed}/{len(all_images)}, kept {n_kept}")

    return n_processed, n_kept, n_detections


def merge_pseudo_into_training(pseudo_dir: Path, merged_dir: Path):
    """Add pseudo-labeled data to the existing merged training set."""
    img_src = pseudo_dir / "images"
    lbl_src = pseudo_dir / "labels"

    if not img_src.exists():
        return 0

    train_img = merged_dir / "train" / "images"
    train_lbl = merged_dir / "train" / "labels"
    train_img.mkdir(parents=True, exist_ok=True)
    train_lbl.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_file in img_src.iterdir():
        if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        lbl_file = lbl_src / (img_file.stem + ".txt")
        if not lbl_file.exists():
            continue

        # Copy to training set (with pseudo_ prefix to identify them)
        shutil.copy2(img_file, train_img / img_file.name)
        shutil.copy2(lbl_file, train_lbl / lbl_file.name)
        count += 1

    return count


def main():
    parser = argparse.ArgumentParser(description="Pseudo-label classification datasets")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained YOLO weights (best.pt)")
    parser.add_argument("--conf", type=float, default=0.7,
                        help="Confidence threshold for pseudo-labels (default: 0.7)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="IoU threshold for NMS (default: 0.45)")
    parser.add_argument("--img-size", type=int, default=640,
                        help="Inference image size (default: 640)")
    parser.add_argument("--merge", action="store_true",
                        help="Also merge pseudo-labeled data into training set")
    args = parser.parse_args()

    # Load model
    from ultralytics import YOLO
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    # Find extra classification directories
    if not EXTRA_DIR.exists():
        print(f"No extra classification data found at {EXTRA_DIR}")
        print("Run scripts/04_download_extra_classification.py first")
        return

    source_dirs = [d for d in EXTRA_DIR.iterdir() if d.is_dir()]
    if not source_dirs:
        print("No subdirectories found in extra_classification/")
        return

    PSEUDO_DIR.mkdir(parents=True, exist_ok=True)

    total_processed = 0
    total_kept = 0
    total_detections = 0

    for src_dir in source_dirs:
        print(f"\n=== Pseudo-labeling: {src_dir.name} ===")
        out_dir = PSEUDO_DIR / src_dir.name

        n_proc, n_kept, n_det = pseudo_label_dataset(
            model=model,
            source_dir=src_dir,
            output_dir=out_dir,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            img_size=args.img_size,
        )

        print(f"  Processed: {n_proc}, Kept: {n_kept}, Detections: {n_det}")
        total_processed += n_proc
        total_kept += n_kept
        total_detections += n_det

    print(f"\n=== Pseudo-labeling complete ===")
    print(f"  Total processed: {total_processed}")
    print(f"  Total kept (high confidence): {total_kept}")
    print(f"  Total detections: {total_detections}")
    print(f"  Pseudo-labels saved to: {PSEUDO_DIR}")

    # Optionally merge into training set
    if args.merge:
        merged_dir = DATA_DIR / "merged"
        if not merged_dir.exists():
            print("\n[!] Merged directory not found — run 01_download_data.py first")
            return

        print(f"\n=== Merging pseudo-labels into training set ===")
        for src_dir in PSEUDO_DIR.iterdir():
            if not src_dir.is_dir():
                continue
            n = merge_pseudo_into_training(src_dir, merged_dir)
            print(f"  {src_dir.name}: added {n} images to training set")

        # Count final training set size
        n_train = len(list((merged_dir / "train" / "images").glob("*")))
        print(f"\n  Training set now: {n_train} images")
        print("\nNext: retrain with expanded dataset:")
        print("  python scripts/06_train_v2.py")
    else:
        print("\nTo merge into training set, run again with --merge:")
        print(f"  python scripts/05_pseudo_label.py --model {args.model} --merge")
        print("\nOr manually review pseudo-labels in:")
        print(f"  {PSEUDO_DIR}")


if __name__ == "__main__":
    main()
