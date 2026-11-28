"""
Part A: Understanding digital images with OpenCV.

Run from the project root:
    python notebooks/part_a_image_basics.py
"""

import cv2
import matplotlib.pyplot as plt

IMAGE_PATH = "data/images/bus_02.jpg"

# --- A.2: Reading an image and inspecting it ---------------------------

# cv2.imread loads the file as a NumPy array.
# It returns None (instead of raising an error) if the path is wrong.
image_bgr = cv2.imread(IMAGE_PATH)
if image_bgr is None:
    raise FileNotFoundError(f"Could not read {IMAGE_PATH}")

print("Type       :", type(image_bgr))
print("Shape      :", image_bgr.shape)   # (height, width, channels)
print("Data type  :", image_bgr.dtype)   # uint8 means values 0 to 255
print("Total size :", image_bgr.size)    # height * width * channels

height, width, channels = image_bgr.shape
print(f"Height = {height}, Width = {width}, Channels = {channels}")

# One pixel = 3 numbers. OpenCV stores them in B, G, R order.
row, col = 150, 100
print(f"Pixel at row {row}, col {col} (B, G, R):", image_bgr[row, col])

# Matplotlib expects R, G, B order, so we convert before displaying.
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
print(f"Same pixel after conversion (R, G, B):", image_rgb[row, col])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(image_bgr)
axes[0].set_title("Shown without conversion (BGR read as RGB)")
axes[1].imshow(image_rgb)
axes[1].set_title("After cv2.COLOR_BGR2RGB")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/part_a_bgr_vs_rgb.png", dpi=80)
plt.show()

# --- A.3: Grayscale conversion ------------------------------------------

# Combines B, G, R into one brightness value per pixel:
# gray = 0.299 * R + 0.587 * G + 0.114 * B
image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

print("\nGrayscale shape:", image_gray.shape)   # no channel dimension now
print(f"Gray value at row {row}, col {col}:", image_gray[row, col])
print("Colour values stored:", image_bgr.size, "| Gray values stored:", image_gray.size)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(image_rgb)
axes[0].set_title("Colour (3 channels)")
axes[1].imshow(image_gray, cmap="gray")   # cmap="gray" tells Matplotlib to use shades of gray
axes[1].set_title("Grayscale (1 channel)")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/part_a_grayscale.png", dpi=80)
plt.show()

# --- A.4: HSV colour space ----------------------------------------------

# OpenCV HSV ranges: H = 0 to 179 (degrees / 2), S = 0 to 255, V = 0 to 255
image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
print("\nHSV shape:", image_hsv.shape)
print(f"Pixel at row {row}, col {col}  BGR: {image_bgr[row, col]}  HSV: {image_hsv[row, col]}")

# Same scene with half the light: every BGR value changes,
# but in HSV only V (brightness) should change.
darker_bgr = (image_bgr * 0.5).astype("uint8")
darker_hsv = cv2.cvtColor(darker_bgr, cv2.COLOR_BGR2HSV)
print(f"Darker pixel                 BGR: {darker_bgr[row, col]}  HSV: {darker_hsv[row, col]}")

hue, saturation, value = cv2.split(image_hsv)   # split into 3 separate 2D arrays

fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
axes[0].imshow(image_rgb)
axes[0].set_title("Original")
axes[1].imshow(hue, cmap="hsv")
axes[1].set_title("H: which colour")
axes[2].imshow(saturation, cmap="gray")
axes[2].set_title("S: how vivid (white = vivid)")
axes[3].imshow(value, cmap="gray")
axes[3].set_title("V: how bright")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/part_a_hsv_channels.png", dpi=80)
plt.show()
