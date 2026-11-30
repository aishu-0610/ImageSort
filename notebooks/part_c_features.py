"""
Part C: Colour feature extraction.

Run from the project root:
    python notebooks/part_c_features.py
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocessing import preprocess_image

# --- C.1: A hue histogram ------------------------------------------------

examples = ["flowers_02", "horses_04", "beach_07"]

fig, axes = plt.subplots(2, len(examples), figsize=(15, 7))
for col, name in enumerate(examples):
    hsv = preprocess_image(f"data/images/{name}.jpg")

    # cv2.calcHist(images, channels, mask, histSize, ranges)
    #   [hsv]      list of images
    #   [0]        channel 0 = Hue
    #   None       no mask, use every pixel
    #   [180]      180 bins, one per hue value
    #   [0, 180]   range of hue values in OpenCV
    hue_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180]).flatten()

    peak = int(np.argmax(hue_hist))
    print(f"{name:12} total pixels counted: {int(hue_hist.sum())}  "
          f"most common hue: {peak} ({int(hue_hist[peak])} pixels)")

    axes[0, col].imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    axes[0, col].set_title(name)
    axes[0, col].axis("off")

    # Colour each bar by its hue so the chart is easy to read
    bar_colours = [plt.cm.hsv(h / 180) for h in range(180)]
    axes[1, col].bar(range(180), hue_hist, color=bar_colours, width=1)
    axes[1, col].set_xlabel("Hue (0 to 179)")
    axes[1, col].set_ylabel("Number of pixels")
    axes[1, col].set_xlim(0, 180)

plt.tight_layout()
plt.savefig("outputs/part_c_hue_histograms.png", dpi=80)
plt.show()

# Histograms ignore WHERE a colour is: flipping the image gives the same histogram
hsv = preprocess_image("data/images/bus_05.jpg")
flipped = cv2.flip(hsv, 1)   # 1 = flip left to right
hist_original = cv2.calcHist([hsv], [0], None, [180], [0, 180])
hist_flipped = cv2.calcHist([flipped], [0], None, [180], [0, 180])
print("\nPixels identical after flip?   ", np.array_equal(hsv, flipped))
print("Histograms identical after flip?", np.array_equal(hist_original, hist_flipped))

# --- C.2: Bins and the 3D HSV histogram ---------------------------------

from src.features import HSV_BINS, extract_hsv_histogram

hsv = preprocess_image("data/images/flowers_02.jpg")

# Same hue channel, counted with 180 bins vs 8 bins
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, n_bins in zip(axes, [180, 8]):
    hist = cv2.calcHist([hsv], [0], None, [n_bins], [0, 180]).flatten()
    width = 180 / n_bins
    centres = [(i + 0.5) * width for i in range(n_bins)]
    ax.bar(centres, hist, width=width * 0.95, color=[plt.cm.hsv(c / 180) for c in centres])
    ax.set_title(f"flowers_02 hue histogram, {n_bins} bins")
    ax.set_xlabel("Hue")
    ax.set_xlim(0, 180)
plt.tight_layout()
plt.savefig("outputs/part_c_bins.png", dpi=80)
plt.show()

histogram = extract_hsv_histogram(hsv)
print(f"\nBins (H, S, V): {HSV_BINS}")
print("Feature vector length:", histogram.shape[0])
print("Sum of all values:", round(float(histogram.sum()), 4))

# Describe the 5 biggest bins in words
h_bins, s_bins, v_bins = HSV_BINS
print("\nTop 5 bins of flowers_02:")
for index in np.argsort(histogram)[::-1][:5]:
    h, s, v = np.unravel_index(index, HSV_BINS)   # 1D position -> (h, s, v) bin numbers
    h_lo, h_hi = h * 180 // h_bins, (h + 1) * 180 // h_bins
    s_lo, s_hi = s * 256 // s_bins, (s + 1) * 256 // s_bins
    v_lo, v_hi = v * 256 // v_bins, (v + 1) * 256 // v_bins
    print(f"  bin {index:3}: H {h_lo:3} to {h_hi:3} | S {s_lo:3} to {s_hi:3} | "
          f"V {v_lo:3} to {v_hi:3} | {histogram[index] * 100:5.1f}% of pixels")

# --- C.3: Feature vectors and the feature matrix --------------------------

from src.dataset import list_images
from src.features import build_feature_matrix

image_paths = list_images("data/images")
features = build_feature_matrix(image_paths)

# One row per image, one column per bin
print(f"\nFeature matrix shape: {features.shape}  "
      f"({features.shape[0]} images x {features.shape[1]} features)")
print("Row 0 is", image_paths[0].name)
print("First 8 values of row 0:", np.round(features[0, :8], 3))

# Rows of similar images should be close together.
# Distance between two rows = how different their colours are.
def distance(name_a, name_b):
    a = features[[p.stem for p in image_paths].index(name_a)]
    b = features[[p.stem for p in image_paths].index(name_b)]
    return np.linalg.norm(a - b)

print("\nDistance between feature vectors (smaller = more similar colours):")
for pair in [("bus_02", "bus_05"), ("bus_02", "flowers_04"), ("bus_02", "dinosaurs_01")]:
    print(f"  {pair[0]:8} vs {pair[1]:13} {distance(*pair):.3f}")
