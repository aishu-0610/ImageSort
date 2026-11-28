"""
Download a subset of the Wang (Corel 1K) image dataset.

Corel 1K is a standard benchmark for Content Based Image Retrieval.
It has 10 categories with 100 photos each (384 x 256 pixels).
This script downloads a few categories into data/images/.

Usage:
    python scripts/download_dataset.py
"""

import urllib.parse
import urllib.request
from pathlib import Path

# Mirror of the Wang dataset hosted on GitHub
BASE_URL = "https://raw.githubusercontent.com/BuenoZ/Wang/main/img/"

# Categories with visibly different colour distributions
CATEGORIES = ["Beach", "Bus", "Dinosaurs", "Flowers", "Horses"]
IMAGES_PER_CATEGORY = 10

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "images"


def download_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for category in CATEGORIES:
        for index in range(1, IMAGES_PER_CATEGORY + 1):
            source_name = f"{category} ({index}).jpg"
            target_path = OUTPUT_DIR / f"{category.lower()}_{index:02d}.jpg"

            if target_path.exists():
                continue

            url = BASE_URL + urllib.parse.quote(source_name)
            urllib.request.urlretrieve(url, target_path)

        print(f"{category}: {IMAGES_PER_CATEGORY} images ready")

    total = len(list(OUTPUT_DIR.glob("*.jpg")))
    print(f"Done. {total} images in {OUTPUT_DIR}")


if __name__ == "__main__":
    download_dataset()
