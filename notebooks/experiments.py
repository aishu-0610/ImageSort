"""
Experiments behind the design choices of ImageSort.

Each experiment changes one thing and measures:
    Clustering on the 50 image subset (K = 5): purity and Adjusted Rand Index
    Retrieval on all of Corel 1K: Precision@10

Run from the project root (takes about a minute):
    python notebooks/experiments.py
Results are printed and saved to outputs/experiment_results.md
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.clustering import cluster_images
from src.dataset import category_of, list_images
from src.evaluation import clustering_scores
from src.preprocessing import blur_image, load_image, resize_image

SUBSET = list_images("data/images")
FULL = list_images("data/corel1k")
SUBSET_CATEGORIES = [category_of(p) for p in SUBSET]
FULL_CATEGORIES = np.array([category_of(p) for p in FULL])

report_lines = []


def report(line=""):
    print(line)
    report_lines.append(line)


# --- Helpers -------------------------------------------------------------

def prepare(paths, blur_kernel):
    """Resize and blur (blur_kernel=1 means no blur). Returns BGR images."""
    images = [resize_image(load_image(p)) for p in paths]
    if blur_kernel > 1:
        images = [blur_image(im, blur_kernel) for im in images]
    return images


def histograms(images, colour_space, bins):
    """Normalized colour histograms in HSV, RGB or grayscale."""
    rows = []
    for image in images:
        if colour_space == "HSV":
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([converted], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256])
        elif colour_space == "RGB":
            hist = cv2.calcHist([image], [0, 1, 2], None, list(bins), [0, 256] * 3)
        else:  # grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [bins[0]], [0, 256])
        hist = hist.flatten()
        rows.append(hist / hist.sum())
    return np.array(rows)


def scale(features, method):
    if method == "square root":
        return np.sqrt(features)
    if method == "StandardScaler":
        return StandardScaler().fit_transform(features)
    return features


def precision_at_10(distance_matrix):
    distances = distance_matrix.copy()
    np.fill_diagonal(distances, np.inf)
    nearest = np.argsort(distances, axis=1)[:, :10]
    return float(np.mean(FULL_CATEGORIES[nearest] == FULL_CATEGORIES[:, None]))


def euclidean_matrix(features):
    return np.array([np.linalg.norm(features - row, axis=1) for row in features])


def chi_square_matrix(features):
    return np.array([np.sum((features - row) ** 2 / (features + row + 1e-10), axis=1)
                     for row in features])


def intersection_matrix(features):
    # Intersection is a similarity (bigger = closer), so negate it to use as a distance
    return np.array([-np.minimum(features, row).sum(axis=1) for row in features])


def evaluate(subset_features, full_features):
    _, labels = cluster_images(subset_features, k=5)
    scores = clustering_scores(labels, SUBSET_CATEGORIES)
    p10 = precision_at_10(euclidean_matrix(full_features))
    return scores["purity"], scores["adjusted_rand_index"], p10


def table_header(first_column):
    report(f"| {first_column} | Features | Purity | ARI | Precision@10 |")
    report("|---|---|---|---|---|")


# --- Load images once ------------------------------------------------------

print("Loading images...")
subset_blurred = prepare(SUBSET, 5)
full_blurred = prepare(FULL, 5)

# --- Experiment 1: colour space and bins -------------------------------------

report("## Experiment 1: Colour space and number of bins")
report("Blur 5x5, square root scaling.\n")
table_header("Colour space, bins")
for colour_space, bins in [("Grayscale", (32,)), ("RGB", (4, 4, 4)), ("RGB", (8, 8, 8)),
                           ("HSV", (4, 2, 2)), ("HSV", (8, 4, 4)), ("HSV", (8, 8, 8)),
                           ("HSV", (16, 4, 4))]:
    sub = scale(histograms(subset_blurred, colour_space, bins), "square root")
    full = scale(histograms(full_blurred, colour_space, bins), "square root")
    purity, ari, p10 = evaluate(sub, full)
    report(f"| {colour_space} {bins} | {sub.shape[1]} | {purity:.2f} | {ari:.2f} | {p10:.3f} |")

# --- Experiment 2: feature scaling ------------------------------------------

report("\n## Experiment 2: Feature scaling")
report("HSV (8, 4, 4), blur 5x5.\n")
table_header("Scaling")
sub_raw = histograms(subset_blurred, "HSV", (8, 4, 4))
full_raw = histograms(full_blurred, "HSV", (8, 4, 4))
for method in ["none", "StandardScaler", "square root"]:
    purity, ari, p10 = evaluate(scale(sub_raw, method), scale(full_raw, method))
    report(f"| {method} | 128 | {purity:.2f} | {ari:.2f} | {p10:.3f} |")

# --- Experiment 3: blur kernel size -------------------------------------------

report("\n## Experiment 3: Gaussian blur kernel size")
report("HSV (8, 4, 4), square root scaling.\n")
table_header("Blur")
for kernel in [1, 3, 5, 7, 15]:
    sub = scale(histograms(prepare(SUBSET, kernel), "HSV", (8, 4, 4)), "square root")
    full = scale(histograms(prepare(FULL, kernel), "HSV", (8, 4, 4)), "square root")
    purity, ari, p10 = evaluate(sub, full)
    name = "none" if kernel == 1 else f"{kernel}x{kernel}"
    report(f"| {name} | 128 | {purity:.2f} | {ari:.2f} | {p10:.3f} |")

# --- Experiment 4: distance measure for retrieval ------------------------------

report("\n## Experiment 4: Distance measure for retrieval")
report("HSV (8, 4, 4), blur 5x5, all 1000 images.\n")
report("| Distance | Precision@10 |")
report("|---|---|")
report(f"| Euclidean on raw histograms | {precision_at_10(euclidean_matrix(full_raw)):.3f} |")
report(f"| Histogram intersection | {precision_at_10(intersection_matrix(full_raw)):.3f} |")
report(f"| Chi square | {precision_at_10(chi_square_matrix(full_raw)):.3f} |")
report(f"| Hellinger (Euclidean on square rooted) | "
       f"{precision_at_10(euclidean_matrix(np.sqrt(full_raw))):.3f} |")

# --- Experiment 5: robustness to noisy query photos -------------------------------

report("\n## Experiment 5: Noisy queries (does the blur earn its place?)")
report("Each query gets random Gaussian noise; the collection stays clean. "
       "HSV (8, 4, 4), square root scaling, all 1000 images.\n")
report("| Noise level (std) | No blur | 3x3 | 5x5 | 7x7 |")
report("|---|---|---|---|---|")

rng = np.random.default_rng(seed=0)
resized = prepare(FULL, 1)
for noise_std in [0, 10, 20, 30]:
    noisy = [np.clip(im + rng.normal(0, noise_std, im.shape), 0, 255).astype("uint8")
             for im in resized]
    row = []
    for kernel in [1, 3, 5, 7]:
        def blurred(images):
            return images if kernel == 1 else [blur_image(im, kernel) for im in images]
        index = scale(histograms(blurred(resized), "HSV", (8, 4, 4)), "square root")
        queries = scale(histograms(blurred(noisy), "HSV", (8, 4, 4)), "square root")
        # Distance from every noisy query to every clean image
        distances = np.array([np.linalg.norm(index - q, axis=1) for q in queries])
        row.append(f"{precision_at_10(distances):.3f}")
    report(f"| {noise_std} | " + " | ".join(row) + " |")

Path("outputs").mkdir(exist_ok=True)
Path("outputs/experiment_results.md").write_text("\n".join(report_lines) + "\n")
print("\nSaved outputs/experiment_results.md")
