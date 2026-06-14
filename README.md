# 🥛 Milk Quality Vision

**Real-time, non-destructive detection of milk coagulation with a 2-stage YOLOv8 pipeline**

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Accuracy](https://img.shields.io/badge/Accuracy-96%25-brightgreen)
![AUC](https://img.shields.io/badge/AUC--ROC-0.987-brightgreen)

---

## 📌 Problem Statement

In dairy plants, incoming raw milk is screened with the **alcohol stability test**: a milk
sample is mixed with alcohol on a plate, and if the milk has begun to spoil (high acidity /
low protein stability) it **coagulates** into visible clots. This test is critical at field
collection points, *before* the milk is pooled into the factory's main silos: if low-stability
milk is missed, it can **clog pasteurization and UHT lines**, force **production stoppages**,
and cause **tonnes of otherwise-good milk to be wasted**.

Today this check relies on a human operator's eye, which is subjective and prone to fatigue.
This project automates it with computer vision: a camera image of the test plate is analyzed
in seconds and the sample is classified as **positive** (coagulated → reject) or **negative**
(clean → accept), giving an objective, operator-independent first line of defense at the
intake stage.

The economics of the two errors are **asymmetric**: a **false negative** (spoiled milk passed
as clean) can contaminate an entire production line, while a **false positive** merely wastes a
single sample. The system is therefore tuned to **minimize false negatives first**.

## 🏗️ Architecture — 2-Stage YOLO Pipeline

```
 Raw camera image                Cropped plate region            Final verdict
┌───────────────────┐  Stage 1 ┌───────────────────┐  Stage 2 ┌───────────────────┐
│  Full-scene photo  │ ───────▶ │  YOLOv8 Detector  │ ───────▶ │ YOLOv8 Classifier │
│ (plate + clutter)  │          │  finds & crops    │          │ positive/negative │
└───────────────────┘          │  the test plate   │          │  + confidence     │
                               └───────────────────┘          └───────────────────┘
```

1. **Stage 1 — Detector (`models/best_detector.pt`)**: a YOLOv8 object-detection model locates
   the test plate in the raw image and auto-crops it, removing background clutter (hands, lab
   bench, lighting noise).
2. **Stage 2 — Classifier (`models/best_classifier.pt`)**: a YOLOv8 classification model
   (224×224) inspects the cropped plate and decides **positive** (coagulated) vs **negative**
   (clean).

Splitting the problem in two makes the classifier far more robust: it always sees a tightly
cropped, normalized view of the sample instead of a noisy full scene. The same classifier is
also reused to **auto-label** new batches of crops (`src/auto_labeler.py`), so the dataset can
grow with minimal manual effort.

## 🗂️ Dataset

Photos of alcohol-stability test plates were captured at an industrial dairy facility
(smartphone camera, varied lighting and angles). The samples were collected over **~3 months
from multiple independent sources** (different drivers / milk deliveries) and transferred in
bulk — which is why many filenames share similar timestamps. They are therefore **independent
samples, not consecutive frames of a single recording**, so exact (MD5) duplicate removal is
sufficient and there is no near-duplicate train/val leakage.

| Split | Positive | Negative | Total |
|---|---|---|---|
| Train | 333 | 284 | 617 |
| Val   | 84  | 72  | 156 |
| **Total** | **417** | **356** | **773** |

The train/val split is produced by `src/data_splitter.py` with a **fixed seed (42)**, so the
split — and therefore the reported results — are fully reproducible.

## 📊 Results

Evaluated on the 156-image validation set (`src/roc_curve.py`):

| Metric | Value |
|---|---|
| Validation accuracy | **96.2%** (150 / 156) |
| AUC-ROC | **0.9871** |
| Optimal threshold | **0.56** (max F1 = 0.9639) |
| False negatives (spoiled milk missed) | **4 / 84** |
| False positives (clean milk flagged) | **2 / 72** |

**Per-class report (at the optimal threshold):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.95 | 0.97 | 0.96 | 72 |
| positive | 0.98 | 0.95 | 0.96 | 84 |

**Confusion matrix (threshold = 0.56):**

|  | Predicted negative | Predicted positive |
|---|---|---|
| **Actual negative** | TN = 70 | FP = 2 |
| **Actual positive** | FN = 4 | TP = 80 |

The optimal classification threshold (0.56) was selected by ROC analysis on the validation set
to maximize F1. The 4 remaining false negatives are visually borderline cases where coagulation
is minimal — difficult to distinguish even by human inspection.

### ROC Curve
![ROC Curve](assets/roc_curve.png)

### Training Curves
![Training Results](assets/training_results.png)

### Confusion Matrix
![Confusion Matrix](assets/confusion_matrix.png)

## 📁 Repository Structure

```
milk-quality-vision/
├── src/
│   ├── crop_pipeline.py      # Stage 1: detect & auto-crop plates from raw images
│   ├── auto_labeler.py       # Auto-sort crops into class folders using the classifier
│   ├── remove_duplicates.py  # MD5-based exact-duplicate image cleaner
│   ├── data_splitter.py      # Seeded shuffle & split of the labeled pool into train/val
│   ├── train.py              # Train the Stage 2 classifier
│   ├── evaluate.py           # Single-image test + misclassification scan
│   └── roc_curve.py          # ROC curve + optimal-threshold analysis
├── models/
│   ├── best_detector.pt      # Stage 1: plate detector weights
│   └── best_classifier.pt    # Stage 2: coagulation classifier weights
├── data/
│   ├── sample_images/        # A few example test-plate photos
│   └── dataset_info.txt      # Dataset description & statistics
├── notebooks/
│   └── demo_inference.ipynb  # End-to-end inference demo
├── assets/                   # Result graphs used in this README
├── data.yaml                 # YOLO detector dataset config
├── requirements.txt
├── LICENSE
└── README.md
```

> The full image dataset and intermediate batches (`dataset_v3/`, `all_data/`, raw photo
> folders, training `runs/`) are excluded from version control via `.gitignore` due to size.
> `data/sample_images/` ships a few examples for a quick test.

## ⚙️ Setup

Requires **Python 3.13**.

```bash
git clone https://github.com/<your-username>/milk-quality-vision.git
cd milk-quality-vision

python -m venv venv
# Windows (PowerShell): venv\Scripts\Activate.ps1
# Linux/macOS:          source venv/bin/activate

pip install -r requirements.txt
```

> **Windows tip:** if you see a `UnicodeEncodeError` when a script prints emoji to the console,
> run `chcp 65001` and `set PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8="1"`) first. This is a
> console-encoding quirk, not a code error.

## 🚀 Usage

All scripts live in `src/` and accept `--help` for the full list of options.

**1. Crop plates from a folder of raw photos (Stage 1):**

```bash
python src/crop_pipeline.py --source path/to/raw_images --name my_batch
```

**2. Auto-label the new crops with the classifier:**

```bash
python src/auto_labeler.py --input Cropped_Samples/my_batch/crops/sample --output Auto_Labeled
```

**3. Remove exact duplicates and split into train/val:**

```bash
python src/remove_duplicates.py --folder path/to/labeled_pool
python src/data_splitter.py --source all_data --output dataset_v3 --ratio 0.8 --seed 42
```

**4. Train the Stage 2 classifier:**

```bash
python src/train.py --data dataset_v3 --epochs 50
# then copy the best run's weights to models/best_classifier.pt
```

**5. Run inference on a single image:**

```bash
python src/evaluate.py --image data/sample_images/test_sample.jpeg
```

**6. Scan a labeled folder for misclassifications:**

```bash
python src/evaluate.py --scan dataset_v3/val/negative --expected negative
python src/evaluate.py --scan dataset_v3/val/positive --expected positive
```

**7. Reproduce the ROC curve, optimal threshold, and confusion matrix:**

```bash
python src/roc_curve.py
```

**8. End-to-end demo (both stages):** open `notebooks/demo_inference.ipynb`.

## 📜 License

Released under the MIT License — see [`LICENSE`](LICENSE).
