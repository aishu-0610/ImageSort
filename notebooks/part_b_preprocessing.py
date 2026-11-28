"""
Part B: Image preprocessing.

Run from the project root:
    python notebooks/part_b_preprocessing.py
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocessing import load_image, resize_image

# --- B.1: Resizing --------------------------------------------------------

landscape = load_image("data/images/beach_01.jpg")
portrait = load_image("data/images/bus_01.jpg")

for name, image in [("beach_01 (landscape)", landscape), ("bus_01 (portrait)", portrait)]:
    resized = resize_image(image)
    print(f"{name:22} before: {image.shape}  after: {resized.shape}  "
          f"pixels: {image.shape[0] * image.shape[1]} -> {resized.shape[0] * resized.shape[1]}")

fig, axes = plt.subplots(2, 2, figsize=(8, 8))
for row_index, image in enumerate([landscape, portrait]):
    resized = resize_image(image)
    axes[row_index, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[row_index, 0].set_title(f"Original {image.shape[:2]}")
    axes[row_index, 1].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    axes[row_index, 1].set_title(f"Resized {resized.shape[:2]}")
for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/part_b_resize.png", dpi=80)
plt.show()

# --- B.2: Noise and filtering -----------------------------------------------

import numpy as np

from src.preprocessing import blur_image


def remove_salt_and_pepper(image, kernel_size=3):
    """Median filter: replaces each pixel with the median of its neighbours."""
    return cv2.medianBlur(image, kernel_size)


rng = np.random.default_rng(seed=42)   # fixed seed so results are repeatable
clean = resize_image(load_image("data/images/flowers_03.jpg"))

# Gaussian noise: add a small random value (mean 0, std 25) to every pixel
gaussian_noise = rng.normal(0, 25, clean.shape)
noisy_gaussian = np.clip(clean + gaussian_noise, 0, 255).astype("uint8")

# Salt and pepper noise: set 5% of pixels to pure black or pure white
noisy_sp = clean.copy()
random_mask = rng.random(clean.shape[:2])
noisy_sp[random_mask < 0.025] = 0
noisy_sp[random_mask > 0.975] = 255


def error(image):
    """Average absolute difference from the clean image (lower is better)."""
    return np.mean(np.abs(image.astype(int) - clean.astype(int)))


rows = [
    ("Gaussian noise", noisy_gaussian),
    ("Salt and pepper", noisy_sp),
]

print("\nAverage pixel error compared with the clean image:")
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for row_index, (noise_name, noisy) in enumerate(rows):
    gaussian_fixed = blur_image(noisy, kernel_size=5)
    median_fixed = remove_salt_and_pepper(noisy, kernel_size=3)
    print(f"  {noise_name:16} noisy: {error(noisy):5.1f}   "
          f"after Gaussian blur: {error(gaussian_fixed):5.1f}   "
          f"after median: {error(median_fixed):5.1f}")

    panels = [
        ("Clean", clean),
        (f"{noise_name}", noisy),
        ("Gaussian blur 5x5", gaussian_fixed),
        ("Median 3x3", median_fixed),
    ]
    for col_index, (title, image) in enumerate(panels):
        axes[row_index, col_index].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[row_index, col_index].set_title(title)
        axes[row_index, col_index].axis("off")

plt.tight_layout()
plt.savefig("outputs/part_b_noise_filters.png", dpi=80)
plt.show()

# Effect of kernel size on a clean photo
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, k in zip(axes, [1, 5, 15, 31]):
    shown = clean if k == 1 else blur_image(clean, kernel_size=k)
    ax.imshow(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB))
    ax.set_title("Original" if k == 1 else f"Gaussian {k}x{k}")
    ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/part_b_kernel_sizes.png", dpi=80)
plt.show()

# --- B.3: Full pipeline ----------------------------------------------------

import time

from src.preprocessing import preprocess_image

image_paths = sorted(Path("data/images").glob("*.jpg"))

start = time.perf_counter()
processed = [preprocess_image(path) for path in image_paths]
elapsed = time.perf_counter() - start

shapes = {image.shape for image in processed}
print(f"\nProcessed {len(processed)} images in {elapsed:.2f} s")
print("Output shapes:", shapes, "| dtype:", processed[0].dtype)

# One example per category: original vs processed
examples = ["beach_02", "bus_05", "dinosaurs_01", "flowers_02", "horses_04"]
fig, axes = plt.subplots(len(examples), 2, figsize=(7, 3.2 * len(examples)))
for row_index, name in enumerate(examples):
    path = f"data/images/{name}.jpg"
    original = load_image(path)
    processed_hsv = preprocess_image(path)
    # Convert back to RGB only so we can look at it
    processed_view = cv2.cvtColor(processed_hsv, cv2.COLOR_HSV2RGB)

    axes[row_index, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[row_index, 0].set_title(f"{name} original {original.shape[:2]}")
    axes[row_index, 1].imshow(processed_view)
    axes[row_index, 1].set_title(f"processed {processed_hsv.shape[:2]}")
for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/part_b_pipeline.png", dpi=80)
plt.show()
