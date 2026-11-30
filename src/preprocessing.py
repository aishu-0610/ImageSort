"""
Image preprocessing functions used before feature extraction.
"""

import cv2

# Every image is brought to this size before we extract features.
# Note: OpenCV's resize takes (width, height), not (height, width).
TARGET_SIZE = (256, 256)


def load_image(path):
    """Read an image from disk in BGR order. Raises an error if it can't be read."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def resize_image(image, size=TARGET_SIZE):
    """
    Resize an image to a fixed size.

    INTER_AREA averages the pixels that get merged together,
    which gives the cleanest result when shrinking an image.
    """
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def blur_image(image, kernel_size=5):
    """
    Smooth an image with a Gaussian filter to reduce noise and fine detail.

    kernel_size must be odd so the kernel has a centre pixel.
    sigmaX=0 lets OpenCV choose the spread of the bell curve from kernel_size.
    """
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=0)


def convert_to_hsv(image_bgr):
    """Convert a BGR image to HSV (H: 0 to 179, S: 0 to 255, V: 0 to 255)."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)


def preprocess_array(image_bgr, size=TARGET_SIZE, blur_kernel=5):
    """
    Full preprocessing pipeline applied to every image:
    resize -> Gaussian blur -> HSV.

    Resizing comes first so the blur has the same effect on every image
    and the later steps run on fewer pixels.
    """
    image = resize_image(image_bgr, size)
    image = blur_image(image, blur_kernel)
    return convert_to_hsv(image)


def preprocess_image(path, size=TARGET_SIZE, blur_kernel=5):
    """Load an image from disk and run the full preprocessing pipeline."""
    return preprocess_array(load_image(path), size, blur_kernel)
