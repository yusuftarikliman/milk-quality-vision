"""Utility: find and remove exact duplicate images in a folder using MD5 hashes.

Data note:
    The samples were collected over ~3 months from multiple independent sources
    (different drivers / deliveries) and transferred in bulk, which is why many
    files share similar timestamps in their names. They are NOT consecutive
    frames of a single burst, so exact (MD5) duplicate removal is sufficient and
    there is no near-duplicate train/val leakage to worry about.

Usage:
    python remove_duplicates.py [--folder IMAGE_DIR]
"""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def find_and_remove_duplicates(folder_path: Path) -> None:
    hashes = set()
    duplicates_count = 0

    print(f"Searching for duplicates in {folder_path}...")

    for file_path in folder_path.iterdir():
        # Only check image files
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            # Compute the file's MD5 fingerprint
            file_hash = hashlib.md5(file_path.read_bytes()).hexdigest()

            if file_hash in hashes:
                print(f"Duplicate found, removing: {file_path.name}")
                file_path.unlink()
                duplicates_count += 1
            else:
                hashes.add(file_hash)

    print("-" * 30)
    print(f"Done! Removed {duplicates_count} duplicate images.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove exact duplicate images from a folder.")
    parser.add_argument("--folder", default=str(ROOT / "raw_batch3"), help="Folder to deduplicate")
    args = parser.parse_args()

    find_and_remove_duplicates(Path(args.folder))


if __name__ == "__main__":
    main()
