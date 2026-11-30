"""
Matplotlib figures for clusters and for choosing K.
"""

from collections import Counter

import cv2
import matplotlib.pyplot as plt

from src.dataset import category_of
from src.preprocessing import load_image


def _show_thumbnail(ax, path):
    image = cv2.cvtColor(load_image(path), cv2.COLOR_BGR2RGB)
    ax.imshow(cv2.resize(image, (128, 96), interpolation=cv2.INTER_AREA))
    ax.set_xticks([])
    ax.set_yticks([])


def plot_clusters(image_paths, labels, output_path, max_per_cluster=10):
    """
    One row per cluster: a label with its size and main category,
    followed by thumbnails of its images.
    """
    clusters = sorted(set(labels))
    fig, axes = plt.subplots(
        len(clusters), max_per_cluster + 1,
        figsize=(1.5 * (max_per_cluster + 1), 1.4 * len(clusters)),
        squeeze=False,
    )

    for row, cluster in enumerate(clusters):
        members = [p for p, lab in zip(image_paths, labels) if lab == cluster]
        top_category, top_count = Counter(category_of(p) for p in members).most_common(1)[0]

        # First column: cluster label and count
        info_ax = axes[row, 0]
        info_ax.axis("off")
        info_ax.text(0.5, 0.5,
                     f"Cluster {cluster}\n{len(members)} images\n"
                     f"mostly {top_category}\n({top_count}/{len(members)})",
                     ha="center", va="center", fontsize=9, fontweight="bold")

        for col in range(max_per_cluster):
            ax = axes[row, col + 1]
            if col < len(members):
                _show_thumbnail(ax, members[col])
                ax.set_title(members[col].stem, fontsize=6)
            else:
                ax.axis("off")

    fig.suptitle("ImageSort: images grouped by colour (K Means)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def plot_k_selection(k_values, inertias, silhouettes, output_path):
    """Elbow curve (inertia) and silhouette score for each K."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    left.plot(k_values, inertias, marker="o")
    left.set_title("Elbow method")
    left.set_xlabel("K (number of clusters)")
    left.set_ylabel("Inertia (lower = tighter clusters)")

    right.plot(k_values, silhouettes, marker="o", color="tab:green")
    right.set_title("Silhouette score")
    right.set_xlabel("K (number of clusters)")
    right.set_ylabel("Silhouette (higher = better separated)")

    for ax in (left, right):
        ax.set_xticks(list(k_values))
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
