"""Stage 2 training: fine-tune a YOLOv8 classification model to distinguish
positive (coagulated/spoiled) from negative (healthy) milk samples.

Usage:
    python train.py [--data DATASET_DIR] [--epochs 50]
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the milk quality classifier.")
    parser.add_argument("--data", default=str(ROOT / "dataset_v3"), help="Classification dataset folder")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=224, help="Input image size")
    args = parser.parse_args()

    # Start from the YOLOv8 Nano classification weights (fast and efficient).
    # Use 'yolov8s-cls.pt' (Small) if you have a stronger GPU.
    model = YOLO("yolov8n-cls.pt")

    print("Starting training of the industrial milk classification model...")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        patience=10,
        lr0=0.001,
        project=str(ROOT / "runs" / "classify"),
        name="industrial_model",
    )

    print("Training completed! Results saved under runs/classify/.")
    print("Copy the best weights to models/best_classifier.pt to use them in the pipeline.")


if __name__ == "__main__":
    main()
