"""
Measuring how good clustering and retrieval results are.

The true categories come from the file names and are only used here,
after the fact. Clustering and retrieval never see them.
"""

from collections import Counter

import numpy as np
from sklearn.metrics import adjusted_rand_score


def cluster_purity(labels, categories):
    """
    Fraction of images that belong to the most common category of their cluster.

    Example: a cluster of 10 images with 8 buses and 2 flowers adds 8
    correct images. 1.0 means every cluster contains a single category.
    """
    correct = 0
    for cluster in set(labels):
        members = [cat for cat, lab in zip(categories, labels) if lab == cluster]
        correct += Counter(members).most_common(1)[0][1]
    return correct / len(labels)


def clustering_scores(labels, categories):
    """Purity and Adjusted Rand Index (1.0 = perfect match, about 0 = random)."""
    return {
        "purity": cluster_purity(labels, categories),
        "adjusted_rand_index": adjusted_rand_score(categories, labels),
    }


def precision_at_k(features, categories, k=10):
    """
    Average Precision@k over the whole collection, leave one out.

    Every image is used once as the query. Its k nearest neighbours
    (excluding itself) are retrieved, and precision is the fraction of
    them that share the query's category.
    """
    categories = np.asarray(categories)
    precisions = []
    for i, query in enumerate(features):
        distances = np.linalg.norm(features - query, axis=1)
        distances[i] = np.inf                     # never return the query itself
        nearest = np.argsort(distances)[:k]
        precisions.append(np.mean(categories[nearest] == categories[i]))
    return float(np.mean(precisions))
