"""
Second round of training with expanded dataset (original + pseudo-labeled).

Key differences from 02_train.py:
  - Starts from the best weights of round 1 (transfer learning from your own model)
  - Lower learning rate (fine-tuning, not training from scratch)
  - Can train a larger model (yolo11l) for ensemble
  - Supports multi-model training for ensemble

Usage:
    # Fine-tune best model on expanded dataset
    python scripts/06_train_v2.py

    # Train larger model for ensemble
    python scripts/06_train_v2.py --model-size l

    # Train both m and l for ensemble
    python scripts/06_train_v2.py --ensemble
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def train_v2(
    model_size: str = "m",
    pretrained_weights: str = None,
    epochs: int = 80,
    batch_size: int = -1,
    img_size: int = 640,
    project: str = None,
    name: str = None,
):
    from ultralytics import YOLO

    dataset_yaml = ROOT / "dataset.yaml"
    if not dataset_yaml.exists():
        print("[!] dataset.yaml not found — run 01_download_data.py first")
        return None

    # Determine starting weights
    if pretrained_weights and Path(pretrained_weights).exists():
        print(f"Starting from: {pretrained_weights}")
        model = YOLO(pretrained_weights)
    else:
        # Try to find round 1 best weights
        r1_best = ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"
        if r1_best.exists() and model_size == "m":
            print(f"Starting from round 1 weights: {r1_best}")
            model = YOLO(str(r1_best))
        else:
            print(f"Starting from pretrained yolo11{model_size}.pt")
            model = YOLO(f"yolo11{model_size}.pt")

    proj = project or str(ROOT / "runs" / "detect")
    run_name = name or f"train_v2_{model_size}"

    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        project=proj,
        name=run_name,

        # Lower LR for fine-tuning
        lr0=0.005,
        lrf=0.01,
        warmup_epochs=3,
        warmup_momentum=0.5,

        # Same augmentations as round 1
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

        # Training settings
        patience=25,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        device=0,
        workers=8,
        exist_ok=True,
    )

    best_path = Path(proj) / run_name / "weights" / "best.pt"
    print(f"\n=== Training complete ===")
    print(f"  Best weights: {best_path}")

    return best_path


def main():
    parser = argparse.ArgumentParser(description="Train v2 — expanded dataset")
    parser.add_argument("--model-size", type=str, default="m", choices=["s", "m", "l", "x"],
                        help="YOLO model size (default: m)")
    parser.add_argument("--pretrained", type=str, default=None,
                        help="Path to pretrained weights")
    parser.add_argument("--epochs", type=int, default=80,
                        help="Number of epochs (default: 80)")
    parser.add_argument("--batch", type=int, default=-1,
                        help="Batch size (-1 = auto)")
    parser.add_argument("--img-size", type=int, default=640,
                        help="Image size (default: 640)")
    parser.add_argument("--ensemble", action="store_true",
                        help="Train both m and l models for ensemble")
    args = parser.parse_args()

    if args.ensemble:
        print("=== Training ensemble: yolo11m + yolo11l ===\n")

        print("--- Model 1: yolo11m ---")
        best_m = train_v2(
            model_size="m",
            pretrained_weights=args.pretrained,
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.img_size,
            name="train_v2_m",
        )

        print("\n--- Model 2: yolo11l ---")
        best_l = train_v2(
            model_size="l",
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.img_size,
            name="train_v2_l",
        )

        print(f"\n=== Ensemble models ready ===")
        print(f"  Model M: {best_m}")
        print(f"  Model L: {best_l}")
        print(f"\nNext: python scripts/07_ensemble_inference.py")
    else:
        train_v2(
            model_size=args.model_size,
            pretrained_weights=args.pretrained,
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.img_size,
        )


if __name__ == "__main__":
    main()
