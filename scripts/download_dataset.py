"""
Download the Wang (Corel 1K) image dataset.

Corel 1K is a standard benchmark for Content Based Image Retrieval.
It has 10 categories with 100 photos each (384 x 256 pixels).

This script creates two folders:
    data/corel1k/   all 1000 images, used to evaluate retrieval
    data/images/    a 50 image subset (5 categories x 10), used for clustering

Usage:
    python scripts/download_dataset.py
"""

import shutil
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Mirror of the Wang dataset hosted on GitHub
BASE_URL = "https://raw.githubusercontent.com/BuenoZ/Wang/main/img/"
ALL_CATEGORIES = ["Africa", "Beach", "Building", "Bus", "Dinosaurs",
                  "Elephants", "Flowers", "Food", "Horses", "Mountains"]
IMAGES_PER_CATEGORY = 100

# Categories used for the small clustering subset
SUBSET_CATEGORIES = ["Beach", "Bus", "Dinosaurs", "Flowers", "Horses"]
SUBSET_PER_CATEGORY = 10

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FULL_DIR = DATA_DIR / "corel1k"
SUBSET_DIR = DATA_DIR / "images"


def download_one(category, index):
    """Download one image, saved as <category>_<number>.jpg (e.g. beach_012.jpg)."""
    target = FULL_DIR / f"{category.lower()}_{index:03d}.jpg"
    if target.exists():
        return
    # Original names look like "Beach (12).jpg"
    url = BASE_URL + urllib.parse.quote(f"{category} ({index}).jpg")
    urllib.request.urlretrieve(url, target)


def download_full_dataset():
    """Download all 1000 images, 8 at a time."""
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(c, i) for c in ALL_CATEGORIES for i in range(1, IMAGES_PER_CATEGORY + 1)]

    print("Downloading Corel 1K (about 30 MB, takes a minute)...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda job: download_one(*job), jobs))

    print(f"Saved {len(list(FULL_DIR.glob('*.jpg')))} images to {FULL_DIR}")


def create_subset():
    """Copy the first few images of selected categories into data/images/."""
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    for category in SUBSET_CATEGORIES:
        for index in range(1, SUBSET_PER_CATEGORY + 1):
            source = FULL_DIR / f"{category.lower()}_{index:03d}.jpg"
            target = SUBSET_DIR / f"{category.lower()}_{index:02d}.jpg"
            if not target.exists():
                shutil.copy(source, target)
    print(f"Subset ready: {len(list(SUBSET_DIR.glob('*.jpg')))} images in {SUBSET_DIR}")


if __name__ == "__main__":
    download_full_dataset()
    create_subset()
