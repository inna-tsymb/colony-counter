#!/usr/bin/env python3
"""
10_test_mendeley.py — Domain diversity test on Mendeley classification datasets.

Runs trained YOLO model on Mendeley images (no bbox ground truth),
compares predicted colony counts with per-plate counts from Excel files.

Usage:
    python scripts/10_test_mendeley.py --weights runs/detect/colony_counter_v2/weights/best.pt
    python scripts/10_test_mendeley.py --weights runs/detect/colony_counter/weights/best.pt
"""

import argparse, json, csv, re
from pathlib import Path
from collections import defaultdict

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "extra_classification"


def parse_plate_number(path: Path) -> int | None:
    """Extract plate number from path like .../Plate 12/photo.jpg"""
    for part in path.parts:
        m = re.match(r"Plate\s+(\d+)", part, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def load_ground_truth_group12(xlsx_path: str) -> dict:
    """
    Parse Group 1,2 Excel. Returns dict:
      { (group, strain, condition): { plate_num: colony_count } }
    """
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    gt = {}
    # Group 1: col1=K.pneumoniae UnCont, col2=K.pneumoniae Cont,
    #           col3=E.coli UnCont, col4=E.coli Cont
    # Group 2: col8=E.coli UnCont, col9=K.pneumoniae UnCont
    keys = [
        (1, "Group 1", "K. pneumoniae", "Uncontrolled"),
        (2, "Group 1", "K. pneumoniae", "Controlled"),
        (3, "Group 1", "E. Coli", "Uncontrolled"),
        (4, "Group 1", "E. Coli", "Controlled"),
        (8, "Group 2", "E. Coli", "Uncontrolled"),
        (9, "Group 2", "K. pneumoniae", "Uncontrolled"),
    ]

    for col_idx, group, strain, condition in keys:
        plate_counts = {}
        for row in rows[5:]:  # data starts at row 5
            plate_name = row[0] if col_idx < 7 else row[7]
            if plate_name is None or "Plate" not in str(plate_name):
                continue
            plate_num = int(re.search(r"(\d+)", str(plate_name)).group(1))
            val = row[col_idx]
            if val is not None and isinstance(val, (int, float)):
                plate_counts[plate_num] = int(val)
        if plate_counts:
            gt[(group, strain, condition)] = plate_counts

    return gt


def load_ground_truth_group34(xlsx_path: str) -> dict:
    """Parse Group 3,4 Excel."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    gt = {}
    # Group 3: col1=P.aeruginosa UnCont, col2=P.aeruginosa Cont
    # Group 4: col6=S.aureus UnCont, col7=S.aureus Cont,
    #          col8=P.aeruginosa UnCont, col9=P.aeruginosa Cont,
    #          col10=K.pneumoniae UnCont, col11=K.pneumoniae Cont,
    #          col12=E.coli UnCont, col13=E.coli Cont
    keys = [
        (1, 0, "Group 3", "Pseudomonas aeruginosa", "Uncontrolled"),
        (2, 0, "Group 3", "Pseudomonas aeruginosa", "Controlled"),
        (6, 5, "Group 4", "S. aureus", "Uncontrolled"),
        (7, 5, "Group 4", "S. aureus", "Controlled"),
        (8, 5, "Group 4", "Pseudomonas aeruginosa", "Uncontrolled"),
        (9, 5, "Group 4", "Pseudomonas aeruginosa", "Controlled"),
        (10, 5, "Group 4", "K. pneumoniae", "Uncontrolled"),
        (11, 5, "Group 4", "K. pneumoniae", "Controlled"),
        (12, 5, "Group 4", "E. coli", "Uncontrolled"),
        (13, 5, "Group 4", "E. coli", "Controlled"),
    ]

    for col_idx, plate_col, group, strain, condition in keys:
        plate_counts = {}
        for row in rows[5:]:
            plate_name = row[plate_col]
            if plate_name is None or "Plate" not in str(plate_name):
                continue
            plate_num = int(re.search(r"(\d+)", str(plate_name)).group(1))
            val = row[col_idx]
            if val is not None and isinstance(val, (int, float)):
                plate_counts[plate_num] = int(val)
        if plate_counts:
            gt[(group, strain, condition)] = plate_counts

    return gt


def find_images(base_dir: Path, source_tag: str = "") -> list:
    """Find all images and extract metadata from path."""
    images = []
    for img_path in sorted(base_dir.rglob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        plate_num = parse_plate_number(img_path)
        rel = img_path.relative_to(base_dir)
        parts = [source_tag] + [p for p in rel.parts] if source_tag else [p for p in rel.parts]
        images.append({
            "path": img_path,
            "plate_num": plate_num,
            "rel_parts": parts,
        })
    return images


def _detect_strain(path_str: str) -> str | None:
    """Detect bacterial strain from path string."""
    ps = path_str.lower()
    # Order matters — check longer patterns first
    if "pseudomonas" in ps or "p.aeruginosa" in ps or "p. aeruginosa" in ps:
        return "pseudomonas"
    if "staph" in ps or "s.aureus" in ps or "s. aureus" in ps:
        return "staphylococcus"
    if "klebsiella" in ps or "k.pneumoniae" in ps or "k. pneumoniae" in ps or "k.pneu" in ps:
        return "klebsiella"
    if "e.coli" in ps or "e. coli" in ps or "e-coli" in ps:
        return "ecoli"
    return None


def _detect_condition(path_str: str) -> str | None:
    """Detect controlled/uncontrolled from path string."""
    ps = path_str.lower()
    if "uncontrolled" in ps or "uncont" in ps:
        return "Uncontrolled"
    if "controlled" in ps or " cont" in ps:
        return "Controlled"
    if "mix" in ps:
        return None  # mixed — skip
    return None


# Map GT strain names to detection keys
_STRAIN_MAP = {
    "K. pneumoniae": "klebsiella",
    "E. Coli": "ecoli",
    "E. coli": "ecoli",
    "Pseudomonas aeruginosa": "pseudomonas",
    "S. aureus": "staphylococcus",
}


def match_image_to_gt(img_info: dict, gt: dict) -> tuple | None:
    """Try to match an image to a ground truth entry based on its path parts."""
    plate_num = img_info["plate_num"]
    if plate_num is None:
        return None

    path_str = " ".join(img_info["rel_parts"])
    detected_strain = _detect_strain(path_str)
    detected_cond = _detect_condition(path_str)

    if detected_strain is None or detected_cond is None:
        return None

    # Detect which dataset (2-strain vs 4-strain) and group
    is_2strain = "mendeley_2strain" in path_str.lower() or "2strain" in path_str.lower()

    for (group, strain, condition), plate_counts in gt.items():
        if plate_num not in plate_counts:
            continue
        gt_strain_key = _STRAIN_MAP.get(strain)
        if gt_strain_key != detected_strain:
            continue
        if condition != detected_cond:
            continue

        # For 2-strain data: match groups 1 & 2
        # For 4-strain data: match groups 3 & 4
        if is_2strain and group not in ("Group 1", "Group 2"):
            continue
        if not is_2strain and group not in ("Group 3", "Group 4"):
            continue

        # Additional disambiguation for Group 1 vs Group 2
        if group == "Group 2":
            # Group 2 has only Uncontrolled, path should have "group 2" or "group2"
            if "group 2" not in path_str.lower() and "group2" not in path_str.lower():
                continue
        if group == "Group 1":
            if "group 2" in path_str.lower() or "group2" in path_str.lower():
                continue

        # For 4-strains, disambiguate Group 3 vs Group 4
        if group == "Group 3":
            if "group3" in path_str.lower() or "group 3" in path_str.lower() or "mccacconkey" in path_str.lower() or "macconkey" in path_str.lower():
                pass  # Group 3 = Pseudomonas on MacConkey
            elif detected_strain == "pseudomonas" and "bh" not in path_str.lower():
                pass  # no BH = likely MacConkey = Group 3
            else:
                continue
        if group == "Group 4":
            if "group4" in path_str.lower() or "group 4" in path_str.lower():
                pass
            elif "bh" in path_str.lower():
                pass  # BH medium = Group 4
            elif detected_strain != "pseudomonas":
                pass  # non-pseudomonas in 4-strains = Group 4
            else:
                continue

        return (group, strain, condition, plate_num, plate_counts[plate_num])

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--save-images", action="store_true",
                        help="Save annotated prediction images")
    parser.add_argument("--xlsx-12", type=str,
                        default=str(ROOT / "data" / "extra_classification" / "mendeley_2strains" / "Dataset count Group 1&2.xlsx"))
    parser.add_argument("--xlsx-34", type=str,
                        default=str(ROOT / "data" / "extra_classification" / "mendeley_4strains" / "Dataset count Group 3&4.xlsx"))
    args = parser.parse_args()

    from ultralytics import YOLO

    print(f"Loading model: {args.weights}")
    model = YOLO(args.weights)

    # Load ground truth
    gt = {}
    for xlsx_path, loader in [
        (args.xlsx_12, load_ground_truth_group12),
        (args.xlsx_34, load_ground_truth_group34),
    ]:
        if Path(xlsx_path).exists():
            gt.update(loader(xlsx_path))
            print(f"  Loaded GT from {Path(xlsx_path).name}")
        else:
            print(f"  [!] Not found: {xlsx_path}")

    print(f"  GT entries: {len(gt)} (group/strain/condition combos)")
    for k, v in gt.items():
        print(f"    {k}: {len(v)} plates")

    # Find images
    images_2s = find_images(DATA_DIR / "mendeley_2strains", source_tag="mendeley_2strains")
    images_4s = find_images(DATA_DIR / "mendeley_4strains", source_tag="mendeley_4strains")
    all_images = images_2s + images_4s
    print(f"\n  Found {len(all_images)} images ({len(images_2s)} 2-strain, {len(images_4s)} 4-strain)")

    # Run inference and collect per-plate predictions
    # Key: (group, strain, condition, plate_num) -> list of pred counts
    plate_preds = defaultdict(list)
    plate_gt = {}
    unmatched = 0

    print(f"\nRunning inference (conf={args.conf})...")
    save_dir = ROOT / "runs" / "mendeley_test"
    if args.save_images:
        save_dir.mkdir(parents=True, exist_ok=True)

    for i, img_info in enumerate(all_images):
        results = model.predict(str(img_info["path"]), verbose=False, conf=args.conf)
        pred_count = len(results[0].boxes) if results[0].boxes is not None else 0

        match = match_image_to_gt(img_info, gt)
        if match:
            group, strain, condition, plate_num, true_count = match
            key = (group, strain, condition, plate_num)
            plate_preds[key].append(pred_count)
            plate_gt[key] = true_count
        else:
            unmatched += 1

        if args.save_images:
            results[0].save(str(save_dir / f"{img_info['path'].stem}_pred.jpg"))

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(all_images)}...")

    print(f"\n  Matched: {len(plate_preds)} plates, Unmatched images: {unmatched}")

    # Aggregate: average prediction per plate
    true_counts = []
    pred_counts = []
    results_rows = []

    for key in sorted(plate_gt.keys()):
        group, strain, condition, plate_num = key
        true_n = plate_gt[key]
        preds = plate_preds[key]
        pred_avg = np.mean(preds)
        pred_med = np.median(preds)

        true_counts.append(true_n)
        pred_counts.append(pred_avg)
        results_rows.append({
            "group": group, "strain": strain, "condition": condition,
            "plate": plate_num, "true_count": true_n,
            "pred_mean": round(pred_avg, 1), "pred_median": round(pred_med, 1),
            "n_images": len(preds), "error": round(abs(true_n - pred_avg), 1),
        })

    true_counts = np.array(true_counts)
    pred_counts = np.array(pred_counts)
    errors = np.abs(true_counts - pred_counts)

    # Overall metrics
    mae = errors.mean()
    denom = (true_counts + pred_counts) / 2.0
    smape_vals = np.where(denom > 0, errors / denom, 0.0)
    smape = smape_vals.mean() * 100
    ss_res = np.sum((true_counts - pred_counts) ** 2)
    ss_tot = np.sum((true_counts - true_counts.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"MENDELEY DOMAIN DIVERSITY TEST")
    print(f"{'='*60}")
    print(f"  Plates evaluated:  {len(true_counts)}")
    print(f"  MAE:               {mae:.2f} colonies")
    print(f"  sMAPE:             {smape:.1f}%")
    print(f"  R²:                {r2:.4f}")
    print(f"  Mean true count:   {true_counts.mean():.1f}")
    print(f"  Mean pred count:   {pred_counts.mean():.1f}")

    # Per-group breakdown
    print(f"\n--- Per-group breakdown ---")
    for group_name in sorted(set(r["group"] for r in results_rows)):
        group_rows = [r for r in results_rows if r["group"] == group_name]
        g_true = np.array([r["true_count"] for r in group_rows])
        g_pred = np.array([r["pred_mean"] for r in group_rows])
        g_errors = np.abs(g_true - g_pred)
        print(f"\n  {group_name} ({len(group_rows)} plates):")
        for strain in sorted(set(r["strain"] for r in group_rows)):
            s_rows = [r for r in group_rows if r["strain"] == strain]
            s_true = np.array([r["true_count"] for r in s_rows])
            s_pred = np.array([r["pred_mean"] for r in s_rows])
            s_mae = np.abs(s_true - s_pred).mean()
            print(f"    {strain}: MAE={s_mae:.1f}, plates={len(s_rows)}, "
                  f"true_avg={s_true.mean():.0f}, pred_avg={s_pred.mean():.0f}")

    # Save CSV
    csv_path = ROOT / "mendeley_test_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results_rows[0].keys())
        writer.writeheader()
        writer.writerows(results_rows)
    print(f"\n  Results saved to {csv_path}")

    # Save metrics JSON
    metrics = {
        "overall": {"mae": float(mae), "smape": float(smape), "r2": float(r2),
                     "n_plates": len(true_counts)},
    }
    metrics_path = ROOT / "mendeley_test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()