"""
K Means clustering of image feature vectors.
"""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42   # fixed seed so results are repeatable


def cluster_images(features, k):
    """
    Group feature vectors into k clusters.

    n_init=10 runs K Means ten times from different starting centres
    and keeps the best result, because K Means can get stuck with a
    poor start.
    Returns the fitted model and one cluster label per image.
    """
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(features)
    return model, labels


def evaluate_k_values(features, k_values):
    """
    Try several values of K and score each one.

    inertia:    total squared distance of images to their cluster centre
                (always falls as K grows; look for the 'elbow')
    silhouette: how well separated the clusters are, from -1 to 1
                (higher is better)
    """
    inertias, silhouettes = [], []
    for k in k_values:
        model, labels = cluster_images(features, k)
        inertias.append(model.inertia_)
        silhouettes.append(silhouette_score(features, labels))
    return inertias, silhouettes
