"""
Colony Counter — Gradio Web Interface

Detects and counts bacterial colonies on Petri dish images
using fine-tuned YOLOv11 model(s) with optional TTA and ensemble.

Usage:
    python app/app.py
    python app/app.py --weights path/to/best.pt --port 7860

    # Ensemble mode
    python app/app.py --weights model1.pt model2.pt --tta
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "colony_counter" / "weights" / "best.pt"

COLORS = [
    (46, 204, 113),
    (52, 152, 219),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
]


def predict_single(image, conf, iou, model):
    results = model.predict(image, conf=conf, iou=iou, max_det=2000, verbose=False)
    result = results[0]
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        return boxes, scores
    return np.zeros((0, 4)), np.zeros(0)


def predict_ensemble_tta(image, conf, iou, models, use_tta=False):
    """Ensemble + optional TTA."""
    try:
        from scripts.ensemble_inference import predict_ensemble
        boxes, scores = predict_ensemble(
            models, image, conf=conf, iou=iou, use_tta=use_tta
        )
        return boxes, scores
    except ImportError:
        pass

    # Fallback: inline simple ensemble
    from itertools import chain

    all_boxes_list = []
    all_scores_list = []

    for model in models:
        bx, sc = predict_single(image, conf * 0.5, iou, model)
        # Normalize
        h, w = image.shape[:2]
        if len(bx) > 0:
            bx_n = bx.copy()
            bx_n[:, [0, 2]] /= w
            bx_n[:, [1, 3]] /= h
            all_boxes_list.append(bx_n)
            all_scores_list.append(sc)
        else:
            all_boxes_list.append(np.zeros((0, 4)))
            all_scores_list.append(np.zeros(0))

    # Simple NMS merge
    all_b = np.concatenate(all_boxes_list) if all_boxes_list else np.zeros((0, 4))
    all_s = np.concatenate(all_scores_list) if all_scores_list else np.zeros(0)

    if len(all_b) == 0:
        return np.zeros((0, 4)), np.zeros(0)

    # Filter
    mask = all_s >= conf
    all_b = all_b[mask]
    all_s = all_s[mask]

    # Denormalize
    h, w = image.shape[:2]
    all_b[:, [0, 2]] *= w
    all_b[:, [1, 3]] *= h

    return all_b, all_s


def annotate(image, boxes, scores):
    annotated = image.copy()

    for i, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = box.astype(int)
        color = COLORS[i % len(COLORS)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{score:.0%}"
        font_scale = 0.4
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(annotated, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    n_colonies = len(boxes)
    count_text = f"Colonies: {n_colonies}"
    font_scale = 1.2
    thickness = 3
    (tw, th), _ = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    margin = 15
    cv2.rectangle(annotated, (margin, margin), (margin + tw + 20, margin + th + 20), (0, 0, 0), -1)
    cv2.rectangle(annotated, (margin, margin), (margin + tw + 20, margin + th + 20), (46, 204, 113), 2)
    cv2.putText(annotated, count_text, (margin + 10, margin + th + 10),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (46, 204, 113), thickness)

    return annotated


def make_summary(boxes, scores):
    n = len(boxes)
    if n > 0:
        return (
            f"## Colony Count: **{n}**\n\n"
            f"| Metric | Value |\n"
            f"|--------|-------|\n"
            f"| Total colonies | {n} |\n"
            f"| Avg confidence | {scores.mean():.1%} |\n"
            f"| Min confidence | {scores.min():.1%} |\n"
            f"| Max confidence | {scores.max():.1%} |\n"
        )
    return "## Colony Count: **0**\n\nNo colonies detected. Try lowering the confidence threshold."


def create_app(models, use_tta_default=False):

    is_ensemble = len(models) > 1

    metrics_text = ""
    metrics_path = ROOT / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
        det = metrics.get("detection", {})
        cnt = metrics.get("counting", {})
        metrics_text = (
            f"**Model performance:** "
            f"mAP50={det.get('mAP50', 'N/A'):.3f} | "
            f"Counting MAE={cnt.get('mae', 'N/A'):.1f} colonies | "
            f"R²={cnt.get('r2', 'N/A'):.3f}"
        )

    mode_label = f"Ensemble ({len(models)} models)" if is_ensemble else "Single model"

    with gr.Blocks(
        title="Colony Counter",
        theme=gr.themes.Soft(primary_hue="green"),
    ) as app:
        gr.Markdown(
            f"# 🧫 Colony Counter\n"
            f"Upload a Petri dish image to detect and count bacterial colonies.\n"
            f"**Mode:** {mode_label} | Fine-tuned YOLOv11\n"
        )
        if metrics_text:
            gr.Markdown(metrics_text)

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="Upload Petri dish image",
                    type="numpy",
                    height=500,
                )
                with gr.Row():
                    conf_slider = gr.Slider(
                        minimum=0.05, maximum=0.95, value=0.25, step=0.05,
                        label="Confidence threshold",
                    )
                    iou_slider = gr.Slider(
                        minimum=0.1, maximum=0.9, value=0.45, step=0.05,
                        label="IoU threshold (NMS)",
                    )
                tta_checkbox = gr.Checkbox(
                    value=use_tta_default,
                    label="Enable TTA (slower but more accurate)",
                )
                detect_btn = gr.Button("🔬 Detect Colonies", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_image = gr.Image(label="Detection result", height=500)
                output_text = gr.Markdown(label="Summary")

        def run_predict(img, conf, iou, use_tta):
            if img is None:
                return None, "No image provided."

            if is_ensemble or use_tta:
                boxes, scores = predict_ensemble_tta(
                    img, conf, iou, models, use_tta=use_tta
                )
            else:
                boxes, scores = predict_single(img, conf, iou, models[0])

            vis = annotate(img, boxes, scores)
            summary = make_summary(boxes, scores)
            return vis, summary

        detect_btn.click(
            fn=run_predict,
            inputs=[input_image, conf_slider, iou_slider, tta_checkbox],
            outputs=[output_image, output_text],
        )

        input_image.change(
            fn=run_predict,
            inputs=[input_image, conf_slider, iou_slider, tta_checkbox],
            outputs=[output_image, output_text],
        )

        gr.Markdown(
            "---\n"
            "**How it works:** The model uses YOLOv11 (pretrained on COCO, fine-tuned on "
            "bacterial colony datasets) to detect individual colonies via bounding boxes. "
            "The total count equals the number of detected bounding boxes.\n\n"
            "**TTA** (Test-Time Augmentation) runs inference on flipped/rotated versions "
            "and fuses results for higher accuracy.\n\n"
            "**Tips:** Lower the confidence threshold to detect faint colonies. "
            "Raise it to reduce false positives on dense plates."
        )

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", type=str, default=[str(DEFAULT_WEIGHTS)])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public link")
    parser.add_argument("--tta", action="store_true", help="Enable TTA by default")
    args = parser.parse_args()

    # Load models
    loaded = []
    for w in args.weights:
        if not Path(w).exists():
            print(f"[!] Weights not found: {w}")
            continue
        print(f"Loading model: {w}")
        loaded.append(YOLO(w))

    if not loaded:
        print("[!] No models loaded. Train a model first.")
        return

    app = create_app(loaded, use_tta_default=args.tta)
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
