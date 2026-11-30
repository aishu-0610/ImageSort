"""
Content based image retrieval: find the images most similar to a query.
"""

import numpy as np


def search(query_features, index_features, top_k=10):
    """
    Return the positions and distances of the top_k most similar images.

    Features are square rooted histograms, so the Euclidean distance
    used here is the Hellinger distance between colour distributions.
    Smaller distance means more similar colours.
    """
    distances = np.linalg.norm(index_features - query_features, axis=1)
    nearest = np.argsort(distances)[:top_k]
    return nearest, distances[nearest]
