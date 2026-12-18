"""
Train YOLOv11 for colony counting.

Usage:
    python scripts/02_train.py                          # defaults: yolo11m, 100 epochs
    python scripts/02_train.py --model yolo11s --epochs 50
    python scripts/02_train.py --resume                 # resume last run
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11m.pt",
                        help="Pretrained model: yolo11n/s/m/l/x.pt (default: yolo11m.pt)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size (-1 for auto)")
    parser.add_argument("--data", type=str, default=str(ROOT / "dataset.yaml"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early stopping patience")
    args = parser.parse_args()

    if args.resume:
        # Find last run
        runs_dir = ROOT / "runs" / "detect"
        if runs_dir.exists():
            last_run = sorted(runs_dir.iterdir())[-1]
            last_weights = last_run / "weights" / "last.pt"
            if last_weights.exists():
                print(f"Resuming from {last_weights}")
                model = YOLO(str(last_weights))
                model.train(resume=True)
                return
        print("No previous run found to resume.")
        return

    print(f"Loading pretrained model: {args.model}")
    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=str(ROOT / "runs" / "detect"),
        name="colony_counter",
        exist_ok=True,
        # Augmentation params tuned for colony images
        hsv_h=0.015,       # slight hue variation
        hsv_s=0.4,         # saturation variation (agar color varies)
        hsv_v=0.3,         # brightness variation (lighting varies)
        degrees=180.0,      # full rotation (colonies have no orientation)
        translate=0.1,
        scale=0.3,          # scale variation (different zoom levels)
        fliplr=0.5,
        flipud=0.5,         # colonies are rotation-invariant
        mosaic=1.0,
        mixup=0.1,
        # Save best and last
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
    )

    # Print final metrics
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    best_weights = ROOT / "runs" / "detect" / "colony_counter" / "weights" / "best.pt"
    print(f"Best weights: {best_weights}")

    # Run validation on best
    best_model = YOLO(str(best_weights))
    val_results = best_model.val(data=args.data)
    print(f"\nValidation mAP50:    {val_results.box.map50:.4f}")
    print(f"Validation mAP50-95: {val_results.box.map:.4f}")


if __name__ == "__main__":
    main()
