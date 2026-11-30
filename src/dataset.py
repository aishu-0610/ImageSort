"""
Helpers for finding images and reading their category from the file name.
"""

from pathlib import Path


def list_images(folder):
    """Return all .jpg files in a folder, sorted by name."""
    return sorted(Path(folder).glob("*.jpg"))


def category_of(path):
    """
    Category from a file name such as 'beach_012.jpg' -> 'beach'.

    Categories are never used to train or cluster. They are only used
    afterwards, to measure how good the results are.
    """
    return Path(path).stem.rsplit("_", 1)[0]
