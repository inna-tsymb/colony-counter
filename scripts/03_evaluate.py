"""
Evaluate the trained colony counting model.

Computes:
  - Standard detection metrics (mAP50, mAP50-95, precision, recall)
  - Colony counting metrics (MAE, sMAPE between predicted vs true colony count)
  - Saves example predictions

Usage:
    python scripts/03_evaluate.py
    python scripts/03_evaluate.py --weights runs/detect/colony_counter/weights/best.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def count_labels(label_path: Path) -> int:
    """Count number of objects in a YOLO label file."""
    if not label_path.exists():
        return 0
    with open(label_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    return len(lines)


def evaluate_counting(model: YOLO, data_yaml: str, split: str = "test"):
    """Evaluate colony counting accuracy (MAE, sMAPE)."""
    import yaml

    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    base_path = Path(cfg["path"])
    img_dir = base_path / cfg.get(split, cfg.get("val", "valid/images"))
    # Derive label dir from image dir
    lbl_dir = img_dir.parent.parent / "labels" / img_dir.name.replace("images", "")
    if not lbl_dir.exists():
        lbl_dir = img_dir.parent.parent / img_dir.name.replace("images", "labels")
    if not lbl_dir.exists():
        # Try sibling labels directory
        lbl_dir = img_dir.parent.with_name("labels")

    image_files = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    )

    true_counts = []
    pred_counts = []
    errors = []

    print(f"\nEvaluating counting on {len(image_files)} images from '{split}' split...")

    for img_path in image_files:
        # True count from label file
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        true_n = count_labels(lbl_path)

        # Predicted count
        results = model.predict(img_path, verbose=False, conf=0.25)
        pred_n = len(results[0].boxes) if results[0].boxes is not None else 0

        true_counts.append(true_n)
        pred_counts.append(pred_n)
        errors.append(abs(true_n - pred_n))

    true_counts = np.array(true_counts)
    pred_counts = np.array(pred_counts)
    errors = np.array(errors, dtype=float)

    # MAE
    mae = errors.mean()

    # sMAPE (symmetric Mean Absolute Percentage Error)
    denom = (true_counts + pred_counts) / 2.0
    smape_vals = np.where(denom > 0, errors / denom, 0.0)
    smape = smape_vals.mean() * 100  # percentage

    # R² (coefficient of determination)
    ss_res = np.sum((true_counts - pred_counts) ** 2)
    ss_tot = np.sum((true_counts - true_counts.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    print(f"\n{'='*50}")
    print(f"COLONY COUNTING METRICS ({split})")
    print(f"{'='*50}")
    print(f"  Images evaluated:  {len(image_files)}")
    print(f"  MAE:               {mae:.2f} colonies")
    print(f"  sMAPE:             {smape:.1f}%")
    print(f"  R²:                {r2:.4f}")
    print(f"  Mean true count:   {true_counts.mean():.1f}")
    print(f"  Mean pred count:   {pred_counts.mean():.1f}")
    print(f"  Max error:         {errors.max():.0f}")
    print(f"  Median error:      {np.median(errors):.1f}")

    # --- Density breakdown ---
    density_bins = [
        ("empty (0)",       0,    0),
        ("sparse (1-20)",   1,   20),
        ("medium (21-100)", 21,  100),
        ("dense (101-500)", 101, 500),
        ("ultra-dense (500+)", 501, 999999),
    ]
    print(f"\n--- Counting by density ---")
    print(f"  {'Bin':<22s} {'N':>5s} {'MAE':>8s} {'sMAPE':>8s} {'R²':>8s}  {'true_avg':>9s} {'pred_avg':>9s}")
    density_results = {}
    for bin_name, lo, hi in density_bins:
        mask = (true_counts >= lo) & (true_counts <= hi)
        n = mask.sum()
        if n == 0:
            continue
        b_true = true_counts[mask]
        b_pred = pred_counts[mask]
        b_err = errors[mask]
        b_mae = b_err.mean()
        b_denom = (b_true + b_pred) / 2.0
        b_smape = np.where(b_denom > 0, b_err / b_denom, 0.0).mean() * 100
        b_ss_res = np.sum((b_true - b_pred) ** 2)
        b_ss_tot = np.sum((b_true - b_true.mean()) ** 2)
        b_r2 = 1 - b_ss_res / b_ss_tot if b_ss_tot > 0 else 0.0
        print(f"  {bin_name:<22s} {n:>5d} {b_mae:>8.1f} {b_smape:>7.1f}% {b_r2:>8.4f}  {b_true.mean():>9.1f} {b_pred.mean():>9.1f}")
        density_results[bin_name] = {"n": int(n), "mae": float(b_mae), "smape": float(b_smape), "r2": float(b_r2)}

    return {
        "mae": float(mae),
        "smape": float(smape),
        "r2": float(r2),
        "n_images": len(image_files),
        "by_density": density_results,
    }


def evaluate_counting_subset(model: YOLO, data_yaml: str, split: str = "test", prefix: str = "hf_"):
    """Evaluate counting on a subset of images matching a filename prefix."""
    import yaml

    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    base_path = Path(cfg["path"])
    img_dir = base_path / cfg.get(split, cfg.get("val", "valid/images"))
    lbl_dir = img_dir.parent.parent / "labels" / img_dir.name.replace("images", "")
    if not lbl_dir.exists():
        lbl_dir = img_dir.parent.parent / img_dir.name.replace("images", "labels")
    if not lbl_dir.exists():
        lbl_dir = img_dir.parent.with_name("labels")

    image_files = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp") and p.name.startswith(prefix)
    )

    if not image_files:
        print(f"\n  No '{prefix}*' images found in {split} split — skipping subset eval.")
        return {}

    true_counts = []
    pred_counts = []
    errors = []

    print(f"\nEvaluating counting on {len(image_files)} '{prefix}*' images from '{split}' split...")

    for img_path in image_files:
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        true_n = count_labels(lbl_path)
        results = model.predict(img_path, verbose=False, conf=0.25)
        pred_n = len(results[0].boxes) if results[0].boxes is not None else 0
        true_counts.append(true_n)
        pred_counts.append(pred_n)
        errors.append(abs(true_n - pred_n))

    true_counts = np.array(true_counts)
    pred_counts = np.array(pred_counts)
    errors = np.array(errors, dtype=float)

    mae = errors.mean()
    denom = (true_counts + pred_counts) / 2.0
    smape_vals = np.where(denom > 0, errors / denom, 0.0)
    smape = smape_vals.mean() * 100
    ss_res = np.sum((true_counts - pred_counts) ** 2)
    ss_tot = np.sum((true_counts - true_counts.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    print(f"\n{'='*50}")
    print(f"COUNTING METRICS — HF subset ({split})")
    print(f"{'='*50}")
    print(f"  Images:    {len(image_files)}")
    print(f"  MAE:       {mae:.2f}")
    print(f"  sMAPE:     {smape:.1f}%")
    print(f"  R²:        {r2:.4f}")
    print(f"  Mean true: {true_counts.mean():.1f}")
    print(f"  Mean pred: {pred_counts.mean():.1f}")

    return {"mae": float(mae), "smape": float(smape), "r2": float(r2), "n_images": len(image_files)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str,
                        default=str(ROOT / "runs/detect/colony_counter/weights/best.pt"))
    parser.add_argument("--data", type=str, default=str(ROOT / "dataset.yaml"))
    parser.add_argument("--split", type=str, default="test",
                        help="Which split to evaluate: test or valid")
    args = parser.parse_args()

    print(f"Loading model: {args.weights}")
    model = YOLO(args.weights)

    # Standard YOLO validation metrics
    print("\n=== Detection Metrics ===")
    val_results = model.val(data=args.data, split="val" if args.split == "valid" else args.split)
    print(f"  mAP50:    {val_results.box.map50:.4f}")
    print(f"  mAP50-95: {val_results.box.map:.4f}")
    print(f"  Precision: {val_results.box.mp:.4f}")
    print(f"  Recall:    {val_results.box.mr:.4f}")

    # Colony counting metrics
    counting_metrics = evaluate_counting(model, args.data, split=args.split)

    # HF-only subset evaluation (images prefixed with "hf_")
    hf_counting = evaluate_counting_subset(model, args.data, args.split, prefix="hf_")

    # Save all metrics
    all_metrics = {
        "detection": {
            "mAP50": float(val_results.box.map50),
            "mAP50-95": float(val_results.box.map),
            "precision": float(val_results.box.mp),
            "recall": float(val_results.box.mr),
        },
        "counting": counting_metrics,
        "counting_hf_subset": hf_counting,
    }
    metrics_path = ROOT / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    # Save example predictions
    print("\nSaving example predictions...")
    test_imgs_dir = ROOT / "data" / "merged" / "images" / "test"
    # Pick up to 20 random examples
    import random
    all_imgs = sorted(test_imgs_dir.glob("*.*"))
    sample = random.sample(all_imgs, min(20, len(all_imgs)))
    model.predict(
        source=[str(p) for p in sample],
        save=True,
        conf=0.25,
        max_det=500,
        project=str(ROOT / "runs" / "predict"),
        name="examples",
        exist_ok=True,
    )
    print(f"  Saved {len(sample)} example predictions")


if __name__ == "__main__":
    main()