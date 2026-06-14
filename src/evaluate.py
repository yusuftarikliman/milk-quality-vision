"""Evaluation toolkit for the milk quality classifier.

Two modes:
  1. Single-image inference (sanity check on a new photo):
         python evaluate.py --image path/to/photo.jpeg
  2. False-positive scan (stress test): runs the classifier over every image
     in a ground-truth folder and reports misclassifications:
         python evaluate.py --scan path/to/val/negative --expected negative
"""

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER_WEIGHTS = ROOT / "models" / "best_classifier.pt"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def predict(model: YOLO, image_path: Path) -> tuple[str, float]:
    """Run the classifier on a single image and return (class_name, confidence %)."""
    result = model.predict(source=str(image_path), verbose=False)[0]
    predicted_class = result.names[result.probs.top1]
    confidence = result.probs.top1conf.item() * 100
    return predicted_class, confidence


def test_single_image(model: YOLO, image_path: Path) -> None:
    """Classify one image and print a formatted verdict."""
    print("Analyzing milk sample...\n")
    predicted_class, confidence = predict(model, image_path)

    print("====== TEST RESULT ======")
    print(f"Model verdict : {predicted_class}")
    print(f"Confidence    : {confidence:.2f}%")
    print("=========================")


def scan_for_errors(model: YOLO, folder: Path, expected_class: str) -> None:
    """Scan a folder of ground-truth images and report every misclassification."""
    if not folder.exists():
        print(f"ERROR: Folder not found! Please check the path: {folder}")
        sys.exit(1)

    images = [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
    print(f"Folder found. Scanning {len(images)} '{expected_class}' images one by one...\n")

    total = len(images)
    if total == 0:
        print("No images found in the folder. Nothing to scan.")
        return

    errors = 0  # track the number of misclassifications
    for image_path in images:
        predicted_class, confidence = predict(model, image_path)

        # Case-insensitive comparison to tolerate label naming differences
        if predicted_class.lower() != expected_class.lower():
            print("====== MISCLASSIFICATION FOUND ======")
            print(f"Image           : {image_path.name}")
            print(f"Ground truth    : {expected_class}")
            print(f"Model predicted : {predicted_class} ({confidence:.2f}% confident)")
            print("=====================================")
            errors += 1

    if errors == 0:
        print("\nScan finished — no misclassifications found.")

    print(f"\nResult: {errors} error(s) out of {total} images ({errors / total * 100:.1f}%)")
    print(f"Accuracy: {(total - errors) / total * 100:.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the milk quality classifier.")
    parser.add_argument("--image", help="Path to a single image to classify")
    parser.add_argument("--scan", help="Folder of ground-truth images to scan for errors")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Minimum confidence to predict positive (default: 0.5)",
    )
    parser.add_argument("--expected", default="negative", help="Expected class for --scan mode (default: negative)")
    parser.add_argument("--weights", default=str(CLASSIFIER_WEIGHTS), help="Path to classifier weights")
    args = parser.parse_args()

    model = YOLO(args.weights)

    if args.image:
        test_single_image(model, Path(args.image))
    elif args.scan:
        scan_for_errors(model, Path(args.scan), args.expected)
    else:
        parser.print_help()
        print("\nPlease provide either --image or --scan.")


if __name__ == "__main__":
    main()
