"""Stage 1 of the pipeline: detect milk sample plates in raw images and
auto-crop them for the downstream classifier.

Usage:
    python crop_pipeline.py [--source RAW_IMAGE_DIR] [--name BATCH_NAME]
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

# Project root (one level above src/)
ROOT = Path(__file__).resolve().parents[1]
DETECTOR_WEIGHTS = ROOT / "models" / "best_detector.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and crop milk sample plates from raw images.")
    parser.add_argument("--source", default=str(ROOT / "raw_batch3"), help="Folder of raw input images")
    parser.add_argument("--project", default=str(ROOT / "Cropped_Samples"), help="Output project folder")
    parser.add_argument("--name", default="batch3", help="Run name (output subfolder)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (lower = more detections)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    args = parser.parse_args()

    # Load the trained object detection model (plate detector)
    model = YOLO(str(DETECTOR_WEIGHTS))

    # Run inference on the source folder and save both annotated images and crops
    model.predict(
        source=args.source,
        save=True,        # annotated full images, useful for diagnosing misses
        save_crop=True,
        conf=args.conf,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
