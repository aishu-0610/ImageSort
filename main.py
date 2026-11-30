"""
ImageSort command line entry point.

    python main.py cluster            group the 50 image subset by colour (K = 5)
    python main.py cluster --k 4      try a different number of clusters
    python main.py evaluate           measure retrieval quality on all of Corel 1K
"""

import argparse
from pathlib import Path

from src.clustering import cluster_images, evaluate_k_values
from src.dataset import category_of, list_images
from src.evaluation import clustering_scores, precision_at_k
from src.features import build_feature_matrix
from src.visualize import plot_clusters, plot_k_selection

SUBSET_DIR = Path("data/images")
FULL_DIR = Path("data/corel1k")
OUTPUT_DIR = Path("outputs")


def run_clustering(k):
    image_paths = list_images(SUBSET_DIR)
    if not image_paths:
        raise SystemExit("No images found. Run: python scripts/download_dataset.py")

    features = build_feature_matrix(image_paths)
    print(f"Feature matrix: {features.shape[0]} images x {features.shape[1]} features")

    # Score a range of K values to support the choice of K
    k_values = range(2, 11)
    inertias, silhouettes = evaluate_k_values(features, k_values)
    plot_k_selection(k_values, inertias, silhouettes, OUTPUT_DIR / "k_selection.png")
    print("\n K   inertia   silhouette")
    for k_value, inertia, silhouette in zip(k_values, inertias, silhouettes):
        print(f"{k_value:2}   {inertia:7.2f}   {silhouette:8.3f}")

    _, labels = cluster_images(features, k)
    print(f"\nK = {k}")
    for cluster in sorted(set(labels)):
        members = [category_of(p) for p, lab in zip(image_paths, labels) if lab == cluster]
        summary = ", ".join(f"{c} {members.count(c)}" for c in sorted(set(members)))
        print(f"  Cluster {cluster}: {len(members):2} images  ({summary})")

    scores = clustering_scores(labels, [category_of(p) for p in image_paths])
    print(f"\nPurity: {scores['purity']:.2f}   "
          f"Adjusted Rand Index: {scores['adjusted_rand_index']:.2f}")

    plot_clusters(image_paths, labels, OUTPUT_DIR / "clusters.png")
    print(f"\nSaved {OUTPUT_DIR / 'clusters.png'} and {OUTPUT_DIR / 'k_selection.png'}")


def run_evaluation(top_k):
    image_paths = list_images(FULL_DIR)
    if not image_paths:
        raise SystemExit("Corel 1K not found. Run: python scripts/download_dataset.py")

    print(f"Extracting features from {len(image_paths)} images...")
    features = build_feature_matrix(image_paths)
    categories = [category_of(p) for p in image_paths]

    precision = precision_at_k(features, categories, k=top_k)
    print(f"Precision@{top_k} on Corel 1K: {precision:.3f}")


def main():
    parser = argparse.ArgumentParser(description="ImageSort: colour based image organisation and retrieval")
    commands = parser.add_subparsers(dest="command", required=True)

    cluster_parser = commands.add_parser("cluster", help="cluster the image subset with K Means")
    cluster_parser.add_argument("--k", type=int, default=5, help="number of clusters (default 5)")

    evaluate_parser = commands.add_parser("evaluate", help="measure retrieval Precision@k on Corel 1K")
    evaluate_parser.add_argument("--top-k", type=int, default=10, help="results per query (default 10)")

    args = parser.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    if args.command == "cluster":
        run_clustering(args.k)
    else:
        run_evaluation(args.top_k)


if __name__ == "__main__":
    main()
