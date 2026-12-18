# Colony Counter — Bacterial Colony Detection & Counting

YOLOv11-based bacterial colony detection model with Gradio web interface.

## Project Structure

```
colony-counter/
├── scripts/
│   ├── 01_download_data.py      # Download & prepare datasets
│   ├── 02_prepare_dataset.py    # Convert annotations to YOLO format
│   ├── 03_train.py              # Train YOLOv11
│   └── 04_evaluate.py           # Evaluate model & counting metrics
├── app/
│   └── app.py                   # Gradio web interface
├── data/                        # Datasets (gitignored)
├── dataset.yaml                 # YOLO dataset config
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
# 1. Download datasets
python scripts/01_download_data.py

# 2. Prepare YOLO-format dataset
python scripts/02_prepare_dataset.py

# 3. Train
python scripts/03_train.py

# 4. Evaluate
python scripts/04_evaluate.py
```

## Run App

```bash
python app/app.py
```
