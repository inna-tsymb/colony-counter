# 🧫 Colony Counter — YOLOv11 Object Detection

**Author:** Kucherova Inna  
**Course:** Machine Learning for Bioinformatics, KSE  
**Date:** 2026-12-18

---

## Task

Automatic bacterial colony counting on Petri dish images using object detection.  
**Approach:** colony count = number of detected bounding boxes.

---

## 1. Datasets

### Training (with bounding boxes)

| Dataset | Images | Source |
|---------|--------|--------|
| AGAR full (5 microbial species) | 18,000 | Zenodo |
| ADBC Veterinary (24 bacterial species) | 369 | Figshare |
| Colony_Counting_and_Detection | 114 | Roboflow |
| HuggingFace colony-cfu-counting-coco | 714 | HuggingFace |
| **Total** | **19,197** | |

**Split:** Train 15,355 / Val 1,920 / Test 1,922

### External testing (domain diversity)

| Dataset | Images | Test type |
|---------|--------|-----------|
| Mendeley 2 strains (K.pneumoniae, E.coli) | 1,211 | Quantitative (Excel GT) |
| Mendeley 4 strains (S.aureus, P.aeruginosa, K.pneumoniae, E.coli) | 2,523 | Quantitative (Excel GT) |
| Micro Colonies (Roboflow, v11) | 165 | Qualitative (no GT counts) |

---

## 2. Model & Training

- **Architecture:** YOLOv11m (pretrained COCO → fine-tuned)
- **Image size:** 640×640
- **Training:** 100 epochs, RTX 5070, ~6.5 hours
- **Augmentations:** rotation 180°, flip, mosaic, mixup, HSV jitter
- **Early stopping:** patience=20, best checkpoint saved automatically

### Training Curves (Round 1)

![Training Curves](report_images/05_results.png)

---

## 3. Test Set Results (1,922 images)

### Detection Metrics

| Metric | Value |
|--------|-------|
| mAP@50 | **0.9118** |
| mAP@50-95 | 0.5840 |
| Precision | 0.9248 |
| Recall | 0.8651 |

### Colony Counting Metrics

| Metric | Value |
|--------|-------|
| MAE | **2.93 colonies** |
| sMAPE | 7.4% |
| R² | **0.846** |

![Detection and Counting Metrics](report_images/01_metrics_overview.png)

---

## 4. Counting Error by Plate Density

| Density bin | N | MAE | sMAPE | R² | True avg | Pred avg |
|-------------|---|-----|-------|----|----------|----------|
| empty (0) | 581 | 3.3 | 7.6% | 0.0000 | 0.0 | 3.3 |
| sparse (1-20) | 771 | **0.4** | 6.0% | 0.9666 | 6.9 | 6.8 |
| medium (21-100) | 488 | **2.3** | 6.7% | 0.7646 | 44.4 | 42.8 |
| dense (101-500) | 78 | 26.3 | 23.4% | 0.4716 | 179.1 | 153.9 |
| ultra-dense (500+) | 4 | 62.2 | 15.3% | -0.6672 | 598.2 | 539.5 |

![MAE by Density](report_images/02_density_mae.png)

**Key insight:** The model excels on sparse (MAE=0.4) and medium (MAE=2.3) plates. Performance degrades on dense/ultra-dense plates where colonies merge and overlap.

---

## 5. HF Subset — External Dataset (72 images)

Evaluation on HuggingFace `colony-cfu-counting-coco` test split — images the model **never saw during training**.

| Metric | Value |
|--------|-------|
| MAE | 15.89 |
| sMAPE | 33.1% |
| R² | **0.870** |

→ Systematic undercounting on dense plates (HF has more dense dishes than the training set).

---

## 6. Mendeley Domain Diversity Test (240 plates)

Evaluation on **completely independent** data — 3,734 images from Mendeley Data (1,211 2-strain + 2,523 4-strain), 6 bacterial strains, 2 culture media types (MacConkey, BHI). Ground truth from dataset authors' Excel files.

| Metric | Value |
|--------|-------|
| MAE | 55.45 |
| sMAPE | 126.6% |
| R² | -5.7541 |
| Mean true count | 26.9 |
| Mean pred count | 61.2 |

![Mendeley MAE by Group](report_images/03_mendeley_mae.png)

**Analysis:**
- **K. pneumoniae** — best result (MAE=25-44), colony morphology closest to training data
- **P. aeruginosa** — worst result (MAE=92), spreading colonies, distinct morphology
- Systematic **overprediction** — model detects "colonies" in background noise
- **Domain shift:** different imaging equipment, media (MacConkey/BHI vs AGAR), lighting

---

## 6b. Micro Colonies — Qualitative Test (165 images)

Additional domain diversity test on Micro Colonies dataset (Roboflow, v11) — micro-colonies significantly smaller than standard ones. No ground truth counts available.

| Metric | Value |
|--------|-------|
| Images | 165 |
| Avg colonies detected | 10.2 |
| Min / Max | 0 / 55 |
| Median | 8 |

→ Model confidently detects micro-colonies on an unseen domain. Without GT counts, quantitative evaluation is not possible.

---

## 7. Confusion Matrix & PR Curve

![Confusion Matrix](report_images/05_confusion_matrix.png)

![PR Curve](report_images/05_PR_curve.png)

### Example Predictions (Validation Set)

![Val Predictions](report_images/06_val_predictions.png)

---

## 8. Cross-Dataset Comparison

![Dataset Comparison](report_images/04_dataset_comparison.png)

---

## 9. Round 2 — Fine-tuning with HF (negative result)

Attempt to improve the model by adding 714 HuggingFace images:
- **Early stopping** at epoch 16/50 (patience=15)
- Best remained epoch 1 = Round 1 weights
- **Conclusion:** 714 new images added to 18,483 existing (~3.7%) did not improve performance — AGAR is already large and diverse enough

### Training Curves (Round 2)

![Round 2 Training Curves](report_images/05_results_v2.png)

---

## 10. Web Interface (Gradio)

```bash
python app/app.py --weights runs/detect/colony_counter/weights/best.pt
```

**Features:**
- Upload a Petri dish image
- Automatic colony counting
- Bounding box visualization
- TTA (Test-Time Augmentation) for improved accuracy
- Ensemble model support

---

## Conclusions

1. **YOLOv11m** achieves **mAP@50 = 0.912** on detection and **MAE = 2.93** on colony counting
2. The model excels on **sparse** (MAE=0.4) and **medium** (MAE=2.3) plates
3. Weak spot — **dense/ultra-dense** plates (MAE=26-62), where colonies merge
4. **R² = 0.846** — strong correlation between true and predicted counts
5. Generalization to external data (HF): **R² = 0.870** with systematic undercounting
6. **Domain diversity** (Mendeley, 240 plates): MAE=55.45 — significant domain shift with overprediction
7. **Micro Colonies** (165 images): qualitative test — model detects micro-colonies on an unseen domain
8. Round 2 fine-tuning (+714 HF images) did not improve — base dataset is already sufficient

### Potential Improvements
- Density-aware models or cascaded approach for dense plates
- Increased image resolution (1280) for dense regions
- SAHI (Slicing Aided Hyper Inference) for ultra-dense cases
- Domain adaptation / fine-tuning on target domain to reduce domain gap
