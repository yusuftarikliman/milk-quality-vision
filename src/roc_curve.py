"""ROC curve analysis for the milk quality classifier.

Scans a validation dataset (positive + negative folders), collects raw
confidence scores, plots the ROC curve, and prints the optimal threshold
that maximises the F1 score.

Usage:
    python src/roc_curve.py
    python src/roc_curve.py --data dataset_v3/val --weights models/best_classifier.pt
    python src/roc_curve.py --save assets/roc_curve.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def collect_scores(model: YOLO, folder: Path) -> tuple[list[float], list[int]]:
    """Run the model on every image in positive/ and negative/ subfolders.

    Returns:
        scores : raw probability that the sample is POSITIVE (0-1)
        labels : ground-truth  1 = positive, 0 = negative
    """
    scores, labels = [], []

    for true_label, subfolder_name in [(1, "positive"), (0, "negative")]:
        subfolder = folder / subfolder_name
        if not subfolder.exists():
            print(f"WARNING: {subfolder} not found, skipping.")
            continue

        images = [f for f in subfolder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
        print(f"  {subfolder_name}: {len(images)} images")

        for img_path in images:
            result = model.predict(source=str(img_path), verbose=False)[0]
            # result.names is a dict like {0: 'negative', 1: 'positive'}
            # We need the probability assigned to the 'positive' class.
            class_names = result.names  # {idx: name}
            positive_idx = next(i for i, n in class_names.items() if n.lower() == "positive")
            prob_positive = result.probs.data[positive_idx].item()

            scores.append(prob_positive)
            labels.append(true_label)

    return scores, labels


def find_best_threshold(fpr, tpr, thresholds, scores, labels):
    """Return the threshold that maximises F1 score on the validation set."""
    best_thresh, best_f1 = 0.5, 0.0
    for t in thresholds:
        preds = [1 if s >= t else 0 for s in scores]
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t
    return best_thresh, best_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="ROC curve for the milk quality classifier.")
    parser.add_argument(
        "--data",
        default=str(ROOT / "dataset_v3" / "val"),
        help="Validation folder containing positive/ and negative/ subfolders",
    )
    parser.add_argument(
        "--weights",
        default=str(ROOT / "models" / "best_classifier.pt"),
        help="Path to classifier weights",
    )
    parser.add_argument(
        "--save",
        default=str(ROOT / "assets" / "roc_curve.png"),
        help="Where to save the ROC curve image",
    )
    args = parser.parse_args()

    data_folder = Path(args.data)
    if not data_folder.exists():
        print(f"ERROR: data folder not found: {data_folder}")
        return

    print(f"Loading model: {args.weights}")
    model = YOLO(args.weights)

    print(f"\nScanning: {data_folder}")
    scores, labels = collect_scores(model, data_folder)

    if not scores:
        print("No images found. Check --data path.")
        return

    # --- ROC curve ---
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    best_thresh, best_f1 = find_best_threshold(fpr, tpr, thresholds, scores, labels)
    best_preds = [1 if s >= best_thresh else 0 for s in scores]

    # --- Console output ---
    print(f"\n{'=' * 45}")
    print(f"  AUC-ROC        : {roc_auc:.4f}")
    print(f"  Best threshold : {best_thresh:.4f}  (max F1 = {best_f1:.4f})")
    print(f"{'=' * 45}")
    print("\nClassification report at best threshold:")
    print(classification_report(labels, best_preds, target_names=["negative", "positive"]))

    cm = confusion_matrix(labels, best_preds)
    tn, fp, fn, tp = cm.ravel()
    print(f"Confusion matrix  (threshold={best_thresh:.2f}):")
    print(f"  True  Negative : {tn}")
    print(f"  False Positive : {fp}  (clean milk flagged as spoiled)")
    print(f"  False Negative : {fn}  (spoiled milk passed as clean  !!!)")
    print(f"  True  Positive : {tp}")

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")

    # Mark the best threshold point
    best_idx = np.argmin(np.abs(thresholds - best_thresh))
    ax.scatter(
        fpr[best_idx], tpr[best_idx],
        color="crimson", zorder=5,
        label=f"Best threshold = {best_thresh:.2f}  (F1={best_f1:.3f})",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve - Milk Quality Classifier")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nROC curve saved -> {save_path}")
    plt.show()


if __name__ == "__main__":
    main()
