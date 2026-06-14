"""Dataset splitter: shuffles the labeled image pool and splits it into
train/val folders in the structure expected by YOLOv8 classification.

The shuffle is seeded (default 42) so the train/val split is deterministic
and the reported results can be reproduced exactly.

Usage:
    python data_splitter.py [--source POOL_DIR] [--output DATASET_DIR] [--ratio 0.8] [--seed 42]
"""

import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
CLASSES = ["positive", "negative"]


def split_dataset(source_dir: Path, output_dir: Path, split_ratio: float = 0.8, seed: int = 42) -> None:
    # Seed the RNG so the split is reproducible across runs and machines.
    random.seed(seed)
    print(f"Shuffling data (seed={seed}) and splitting {split_ratio:.0%} train / {1 - split_ratio:.0%} val...\n")

    for cls in CLASSES:
        src_cls_dir = source_dir / cls
        if not src_cls_dir.exists():
            print(f"ERROR: {src_cls_dir} not found!")
            continue

        # Target folders in the layout YOLOv8 expects
        train_cls_dir = output_dir / "train" / cls
        val_cls_dir = output_dir / "val" / cls
        train_cls_dir.mkdir(parents=True, exist_ok=True)
        val_cls_dir.mkdir(parents=True, exist_ok=True)

        images = [f for f in src_cls_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]

        # Critical: shuffle before splitting to avoid ordering bias
        random.shuffle(images)
        split_index = int(len(images) * split_ratio)
        train_images = images[:split_index]
        val_images = images[split_index:]

        for img in train_images:
            shutil.copy(img, train_cls_dir / img.name)
        for img in val_images:
            shutil.copy(img, val_cls_dir / img.name)

        print(f"Class '{cls}':")
        print(f" - Total: {len(images)} images")
        print(f" - Train: {len(train_images)}")
        print(f" - Val:   {len(val_images)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a labeled image pool into train/val sets.")
    parser.add_argument("--source", default=str(ROOT / "all_data"), help="Source pool with class subfolders")
    parser.add_argument("--output", default=str(ROOT / "dataset_v3"), help="Output dataset folder")
    parser.add_argument("--ratio", type=float, default=0.8, help="Train split ratio (default 0.8)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the shuffle (default 42)")
    args = parser.parse_args()

    split_dataset(Path(args.source), Path(args.output), args.ratio, args.seed)
    print("Split completed successfully! Ready for model training.")


if __name__ == "__main__":
    main()
