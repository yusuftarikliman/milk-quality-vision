"""Auto-labeling tool: uses the trained classifier to sort cropped sample
images into class folders (positive / negative), bootstrapping new labeled data.

Usage:
    python auto_labeler.py [--input CROPS_DIR] [--output OUTPUT_DIR]
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER_WEIGHTS = ROOT / "models" / "best_classifier.pt"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-label cropped images using the trained classifier.")
    parser.add_argument(
        "--input",
        default=str(ROOT / "Cropped_Samples" / "batch3" / "crops" / "sample"),
        help="Folder containing cropped, unlabeled images",
    )
    parser.add_argument("--output", default=str(ROOT / "Auto_Labeled"), help="Output base folder")
    args = parser.parse_args()

    input_folder = Path(args.input)
    output_base = Path(args.output)

    # Load the trained classification model
    model = YOLO(str(CLASSIFIER_WEIGHTS))

    # Collect all images in the input folder
    images = [f for f in input_folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
    print(f"Analyzing {len(images)} images with the classifier. Please wait...")

    # Classify each image and copy it into the folder matching its predicted class
    for img_path in images:
        result = model.predict(source=str(img_path), verbose=False)[0]
        predicted_class = result.names[result.probs.top1]

        # Create the target class folder automatically based on the prediction
        target_folder = output_base / predicted_class
        target_folder.mkdir(parents=True, exist_ok=True)

        shutil.copy(img_path, target_folder / img_path.name)

    print(f"Done! All images have been sorted by class into '{output_base}'.")


if __name__ == "__main__":
    main()
