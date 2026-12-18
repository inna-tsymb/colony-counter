"""
Ensemble inference + TTA for maximum colony counting quality.

Combines predictions from multiple YOLO models using Weighted Boxes Fusion (WBF).
Optionally applies Test-Time Augmentation (TTA).

Usage:
    # Single model with TTA
    python scripts/07_ensemble_inference.py --models runs/detect/train/weights/best.pt --image test.jpg --tta

    # Ensemble of two models + TTA
    python scripts/07_ensemble_inference.py \
        --models runs/detect/train_v2_m/weights/best.pt runs/detect/train_v2_l/weights/best.pt \
        --image test.jpg --tta

    # Evaluate ensemble on validation set
    python scripts/07_ensemble_inference.py \
        --models runs/detect/train_v2_m/weights/best.pt runs/detect/train_v2_l/weights/best.pt \
        --eval-dir data/merged/val/images --tta
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from ultralytics import YOLO


def wbf_1class(
    boxes_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    weights: Optional[List[float]] = None,
    iou_thr: float = 0.5,
    skip_box_thr: float = 0.01,
) -> tuple:
    """
    Simple Weighted Boxes Fusion for single-class detection.
    boxes in [x1, y1, x2, y2] normalized to [0,1].
    """
    if weights is None:
        weights = [1.0] * len(boxes_list)

    all_boxes = []
    for i, (boxes, scores) in enumerate(zip(boxes_list, scores_list)):
        for j in range(len(boxes)):
            if scores[j] >= skip_box_thr:
                all_boxes.append({
                    "box": boxes[j],
                    "score": scores[j] * weights[i],
                    "model_idx": i,
                    "matched": False,
                })

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros(0)

    # Sort by score descending
    all_boxes.sort(key=lambda x: -x["score"])

    clusters = []
    for det in all_boxes:
        matched = False
        for cluster in clusters:
            # IoU with cluster representative (average box)
            iou = _iou(det["box"], cluster["avg_box"])
            if iou > iou_thr:
                cluster["members"].append(det)
                # Update average box
                boxes_in = np.array([m["box"] for m in cluster["members"]])
                scores_in = np.array([m["score"] for m in cluster["members"]])
                w = scores_in / scores_in.sum()
                cluster["avg_box"] = (boxes_in * w[:, None]).sum(axis=0)
                cluster["avg_score"] = scores_in.mean()
                matched = True
                break
        if not matched:
            clusters.append({
                "avg_box": det["box"].copy(),
                "avg_score": det["score"],
                "members": [det],
            })

    n_models = len(boxes_list)
    fused_boxes = []
    fused_scores = []
    for cluster in clusters:
        fused_boxes.append(cluster["avg_box"])
        # Confidence scales with how many models agree
        model_count = len(set(m["model_idx"] for m in cluster["members"]))
        fused_scores.append(cluster["avg_score"] * min(model_count / n_models, 1.0))

    return np.array(fused_boxes), np.array(fused_scores)


def _iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def tta_transforms(image: np.ndarray) -> list:
    """Return list of (transformed_image, inverse_fn) tuples."""
    h, w = image.shape[:2]
    transforms = []

    # Original
    transforms.append((image, lambda bx: bx))

    # Horizontal flip
    flipped_h = cv2.flip(image, 1)
    def inv_hflip(bx):
        bx2 = bx.copy()
        bx2[:, [0, 2]] = 1.0 - bx[:, [2, 0]]
        return bx2
    transforms.append((flipped_h, inv_hflip))

    # Vertical flip
    flipped_v = cv2.flip(image, 0)
    def inv_vflip(bx):
        bx2 = bx.copy()
        bx2[:, [1, 3]] = 1.0 - bx[:, [3, 1]]
        return bx2
    transforms.append((flipped_v, inv_vflip))

    # 90-degree rotation
    rot90 = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    def inv_rot90(bx):
        # (x1,y1,x2,y2) in rotated space → original
        bx2 = np.zeros_like(bx)
        bx2[:, 0] = bx[:, 1]           # x = y_rot
        bx2[:, 1] = 1.0 - bx[:, 2]     # y = 1 - x2_rot
        bx2[:, 2] = bx[:, 3]           # x2 = y2_rot
        bx2[:, 3] = 1.0 - bx[:, 0]     # y2 = 1 - x1_rot
        return bx2
    transforms.append((rot90, inv_rot90))

    return transforms


def predict_ensemble(
    models: List[YOLO],
    image: np.ndarray,
    conf: float = 0.25,
    iou: float = 0.45,
    use_tta: bool = False,
    weights: Optional[List[float]] = None,
    wbf_iou: float = 0.5,
) -> tuple:
    """
    Run ensemble inference.
    Returns (boxes_xyxy_pixels, scores).
    """
    h, w = image.shape[:2]

    all_boxes = []
    all_scores = []

    for model in models:
        if use_tta:
            transforms = tta_transforms(image)
        else:
            transforms = [(image, lambda bx: bx)]

        for t_img, inv_fn in transforms:
            results = model.predict(t_img, conf=conf * 0.5, iou=iou, verbose=False)
            if len(results) == 0 or len(results[0].boxes) == 0:
                all_boxes.append(np.zeros((0, 4)))
                all_scores.append(np.zeros(0))
                continue

            boxes = results[0].boxes.xyxyn.cpu().numpy()  # normalized
            scores = results[0].boxes.conf.cpu().numpy()

            # Apply inverse transform
            if len(boxes) > 0:
                boxes = inv_fn(boxes)
                # Clip
                boxes = np.clip(boxes, 0, 1)

            all_boxes.append(boxes)
            all_scores.append(scores)

    # Fuse with WBF
    fused_boxes, fused_scores = wbf_1class(
        all_boxes, all_scores, iou_thr=wbf_iou
    )

    # Filter by final confidence
    mask = fused_scores >= conf
    fused_boxes = fused_boxes[mask]
    fused_scores = fused_scores[mask]

    # Denormalize
    if len(fused_boxes) > 0:
        fused_boxes[:, [0, 2]] *= w
        fused_boxes[:, [1, 3]] *= h

    return fused_boxes, fused_scores


def draw_detections(image, boxes, scores, color=(0, 255, 0)):
    vis = image.copy()
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, f"{score:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Colony count
    cv2.putText(vis, f"Count: {len(boxes)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return vis


def main():
    parser = argparse.ArgumentParser(description="Ensemble + TTA inference")
    parser.add_argument("--models", nargs="+", required=True,
                        help="Paths to YOLO model weights")
    parser.add_argument("--weights", nargs="+", type=float, default=None,
                        help="Per-model weights for WBF")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to single image")
    parser.add_argument("--eval-dir", type=str, default=None,
                        help="Directory of images for batch evaluation")
    parser.add_argument("--conf", type=float, default=0.3,
                        help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold")
    parser.add_argument("--wbf-iou", type=float, default=0.5,
                        help="WBF IoU threshold")
    parser.add_argument("--tta", action="store_true",
                        help="Enable Test-Time Augmentation")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for visualization")
    args = parser.parse_args()

    # Load models
    print(f"Loading {len(args.models)} model(s)...")
    models = [YOLO(p) for p in args.models]

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            print(f"[!] Cannot read: {args.image}")
            return

        boxes, scores = predict_ensemble(
            models, image,
            conf=args.conf, iou=args.iou,
            use_tta=args.tta, weights=args.weights,
            wbf_iou=args.wbf_iou,
        )

        print(f"Colony count: {len(boxes)}")
        vis = draw_detections(image, boxes, scores)

        out_path = args.output or "ensemble_result.jpg"
        cv2.imwrite(out_path, vis)
        print(f"Saved: {out_path}")

    elif args.eval_dir:
        eval_dir = Path(args.eval_dir)
        images = sorted(eval_dir.glob("*.*"))
        images = [p for p in images if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}]

        label_dir = eval_dir.parent / "labels"

        counts_pred = []
        counts_true = []

        for img_path in images:
            image = cv2.imread(str(img_path))
            if image is None:
                continue

            boxes, scores = predict_ensemble(
                models, image,
                conf=args.conf, iou=args.iou,
                use_tta=args.tta, weights=args.weights,
                wbf_iou=args.wbf_iou,
            )

            pred_count = len(boxes)
            counts_pred.append(pred_count)

            # Ground truth count from label file
            lbl_file = label_dir / (img_path.stem + ".txt")
            if lbl_file.exists():
                with open(lbl_file) as f:
                    true_count = sum(1 for line in f if line.strip())
            else:
                true_count = 0
            counts_true.append(true_count)

        counts_pred = np.array(counts_pred)
        counts_true = np.array(counts_true)

        mae = np.mean(np.abs(counts_pred - counts_true))
        denom = (np.abs(counts_pred) + np.abs(counts_true))
        denom[denom == 0] = 1
        smape = np.mean(2 * np.abs(counts_pred - counts_true) / denom) * 100
        ss_res = np.sum((counts_true - counts_pred) ** 2)
        ss_tot = np.sum((counts_true - counts_true.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        tta_str = "+TTA" if args.tta else ""
        print(f"\n=== Ensemble ({len(models)} models{tta_str}) evaluation ===")
        print(f"  Images:  {len(counts_pred)}")
        print(f"  MAE:     {mae:.2f}")
        print(f"  sMAPE:   {smape:.1f}%")
        print(f"  R²:      {r2:.4f}")

        metrics = {
            "n_models": len(models),
            "tta": args.tta,
            "n_images": len(counts_pred),
            "mae": round(mae, 2),
            "smape": round(smape, 1),
            "r2": round(r2, 4),
        }
        out = args.output or "ensemble_metrics.json"
        with open(out, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  Saved: {out}")
    else:
        print("Provide --image or --eval-dir")


if __name__ == "__main__":
    main()
