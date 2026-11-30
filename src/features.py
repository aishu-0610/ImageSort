"""
Colour feature extraction: turns images into feature vectors.
"""

import cv2
import numpy as np

from src.preprocessing import preprocess_array, preprocess_image

# Number of bins for each channel: (Hue, Saturation, Value).
# 8 x 4 x 4 = 128 bins, so every image becomes 128 numbers.
HSV_BINS = (8, 4, 4)

# Value ranges of each channel in OpenCV
HSV_RANGES = [0, 180, 0, 256, 0, 256]


def extract_hsv_histogram(hsv_image, bins=HSV_BINS):
    """
    Build a 3D HSV colour histogram and return it as a 1D feature vector.

    Each bin counts pixels with a particular combination of hue,
    saturation and value. The counts are divided by the total so they
    become proportions that add up to 1, which makes the feature
    independent of image size.
    """
    hist = cv2.calcHist([hsv_image], [0, 1, 2], None, list(bins), HSV_RANGES)
    hist = hist.flatten()
    return hist / hist.sum()


def sqrt_scale(features):
    """
    Square root scaling for histogram features.

    A few large bins (for example a plain background) can dominate a
    histogram. Taking the square root shrinks large values and boosts
    small ones, so every colour present in the image has a fair say.
    Euclidean distance between square rooted histograms is the
    Hellinger distance, a standard way to compare distributions.
    """
    return np.sqrt(features)


def extract_features(path, bins=HSV_BINS):
    """Full feature pipeline for one image: preprocess, histogram, square root scaling."""
    hsv_image = preprocess_image(path)
    return sqrt_scale(extract_hsv_histogram(hsv_image, bins))


def extract_features_from_array(image_bgr, bins=HSV_BINS):
    """Same as extract_features, for an image already in memory (e.g. an upload)."""
    return sqrt_scale(extract_hsv_histogram(preprocess_array(image_bgr), bins))


def build_feature_matrix(image_paths, bins=HSV_BINS):
    """
    Stack the feature vectors of many images into one matrix.

    Shape: (number of images, number of bins). Row i describes image i.
    """
    return np.array([extract_features(path, bins) for path in image_paths])
