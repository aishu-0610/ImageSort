# ImageSort

**Content based image organisation and retrieval using classical image processing.**

ImageSort groups a collection of photos by their colour characteristics and finds visually similar images for any query photo. It is built entirely with classical techniques (OpenCV, HSV colour histograms, K Means), without deep learning, and is evaluated on the Corel 1K benchmark.

![Search by image](docs/app_search.png)

## Problem Statement

Photo collections grow faster than anyone can label them. Searching by file name or manual tags does not scale, and many images have no useful metadata at all. Content Based Image Retrieval (CBIR) solves this by comparing the images themselves: a user provides an example photo, and the system returns images that look similar.

This project builds a CBIR pipeline from first principles to answer two questions:

1. Can unlabelled photos be organised into meaningful groups using colour alone?
2. Given a query photo, how accurately can visually similar photos be retrieved?

## Objectives

* Build an image preprocessing pipeline (resizing, noise reduction, colour space conversion)
* Represent each image as a compact colour feature vector
* Group images by colour similarity with K Means clustering
* Retrieve the most similar images for any query photo
* Measure results quantitatively and justify every design choice with experiments
* Provide an interactive web app for search and browsing

## Features

* **Search by image:** pick a photo from the collection or upload your own, and get the most similar images ranked by colour distance
* **Dominant colours:** shows the main colours that drive each search
* **Automatic grouping:** K Means clusters photos by colour, with an adjustable number of clusters
* **Evaluation:** Precision@10 for retrieval; purity and Adjusted Rand Index for clustering
* **Reproducible experiments:** one script tests every design decision

## Results

| Task | Data | Metric | Score |
|---|---|---|---|
| Retrieval | Corel 1K (1000 images, 10 categories) | Precision@10 | **0.727** |
| Clustering (K = 5) | 50 image subset, 5 categories | Purity | **0.88** |
| Clustering (K = 5) | 50 image subset, 5 categories | Adjusted Rand Index | **0.72** |

![Clusters](docs/clusters.png)

Dinosaurs, horses and buses form clean clusters. Beach photos are the hardest category: they vary widely (people, sand, sea, buildings), so some are grouped with visually similar photos from other categories.

## Technologies Used

| Purpose | Library |
|---|---|
| Image processing | OpenCV |
| Numerical computing | NumPy |
| Clustering and metrics | Scikit-learn |
| Visualisation | Matplotlib |
| Web app | Streamlit |

## Project Architecture

```
               ┌─────────────────────── Preprocessing ───────────────────────┐
Image (BGR) ──►│ Resize 256×256 ──► Gaussian blur 5×5 ──► Convert to HSV      │
               └──────────────────────────────┬──────────────────────────────┘
                                              ▼
               ┌──────────────────── Feature extraction ─────────────────────┐
               │ 3D HSV histogram (8×4×4 = 128 bins) ──► normalize ──► √      │
               └──────────────────────────────┬──────────────────────────────┘
                                              ▼
                              128 number feature vector per image
                                ┌─────────────┴─────────────┐
                                ▼                           ▼
                        K Means clustering         Nearest neighbour search
                       (organise collection)      (Hellinger distance, top k)
```

```
ImageSort/
├── app.py                     Streamlit web app
├── main.py                    Command line: clustering and evaluation
├── src/
│   ├── preprocessing.py       load, resize, blur, HSV conversion
│   ├── features.py            HSV histograms, square root scaling, feature matrix
│   ├── clustering.py          K Means and choosing K
│   ├── retrieval.py           similarity search
│   ├── evaluation.py          purity, Adjusted Rand Index, Precision@k
│   ├── visualize.py           cluster grid and K selection plots
│   └── dataset.py             file listing and category labels
├── notebooks/                 step by step exploration scripts and experiments
├── scripts/download_dataset.py
├── docs/                      figures used in this README
└── requirements.txt
```

## Implementation Methodology

### 1. Preprocessing

* **Resize to 256 × 256** with `INTER_AREA` interpolation. This gives every image the same size, so processing time and blur strength are consistent, including for large user uploads. Distorting the aspect ratio is acceptable because colour histograms depend on colour proportions, not shapes.
* **Gaussian blur (5 × 5)** to suppress sensor grain before measuring colours.
* **Convert BGR to HSV.** HSV separates colour (hue, saturation) from brightness (value), so the same object under different lighting produces similar features.

### 2. Colour features

* A **3D HSV histogram** counts pixels in every combination of 8 hue, 4 saturation and 4 value ranges, which gives 128 bins. Hue gets the most bins because it determines which colour a pixel is.
* Counts are **normalized** to proportions that sum to 1.
* A **square root** is applied to every value. Without it, a few large bins (for example a plain background) dominate the distance between images. Euclidean distance on square rooted histograms equals the **Hellinger distance**, a standard measure for comparing distributions.

### 3. Clustering

K Means (`n_init=10`, fixed random seed) on the 128 dimensional features. K was chosen using the elbow method and the silhouette score. The silhouette score is nearly flat between K = 4 and K = 6, so K = 5 was chosen to match the number of photo categories in the subset.

![Choosing K](docs/k_selection.png)

### 4. Retrieval and evaluation

The query is processed with the same pipeline, and images are ranked by distance to it. Precision@10 is measured leave one out: every one of the 1000 images is used as a query, and precision is the fraction of its 10 nearest neighbours that share its category. Category labels are used only for evaluation, never for clustering or search.

## Experiments

Every design choice was tested by changing one factor at a time (`python notebooks/experiments.py`).

**Colour space and bins** (square root scaling):

| Features | Size | Purity | ARI | Precision@10 |
|---|---|---|---|---|
| Grayscale, 32 bins | 32 | 0.70 | 0.46 | 0.457 |
| RGB 4×4×4 | 64 | 0.86 | 0.67 | 0.693 |
| RGB 8×8×8 | 512 | 0.90 | 0.76 | 0.728 |
| **HSV 8×4×4 (chosen)** | **128** | **0.88** | **0.72** | **0.727** |
| HSV 8×8×8 | 512 | 0.92 | 0.80 | 0.740 |

HSV with 128 features matches RGB with 512 features. Grayscale performs far worse, which confirms that colour information is essential. HSV 8×8×8 scores slightly higher but needs four times as many features; 8×4×4 was kept as the better balance.

**Feature scaling** (HSV 8×4×4):

| Scaling | Purity | ARI | Precision@10 |
|---|---|---|---|
| None | 0.66 | 0.37 | 0.617 |
| StandardScaler | 0.62 | 0.41 | 0.607 |
| **Square root** | **0.88** | **0.72** | **0.727** |

StandardScaler does not help, because it inflates bins that are almost always empty. The square root gives the largest single improvement in the project.

**Distance measure** for retrieval: Euclidean on raw histograms 0.617, histogram intersection 0.706, chi square 0.721, **Hellinger 0.727**.

**Gaussian blur and noisy queries:** on the clean Corel photos, blurring makes almost no difference (0.733 without blur, 0.727 with 5 × 5). With noisy query photos it matters a great deal:

| Query noise (std) | No blur | 5×5 blur |
|---|---|---|
| 0 | 0.733 | 0.727 |
| 10 | 0.643 | 0.718 |
| 20 | 0.511 | 0.698 |
| 30 | 0.402 | 0.676 |

The blur costs 0.006 on clean images and protects retrieval when users upload grainy photos.

## Installation

```bash
git clone https://github.com/aishu-0610/ImageSort.git
cd ImageSort
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_dataset.py
```

The download script fetches the Corel 1K images (about 30 MB) into `data/corel1k/` and copies a 50 image subset into `data/images/`.

## Usage

**Web app**

```bash
streamlit run app.py
```

**Command line**

```bash
python main.py cluster            # cluster the 50 image subset (K = 5), saves outputs/clusters.png
python main.py cluster --k 4      # try another number of clusters
python main.py evaluate           # Precision@10 on all 1000 images
python notebooks/experiments.py   # rerun all experiments
```

## Limitations

* Colour histograms ignore spatial layout: an image with a red top and blue bottom has the same features as one with a blue top and red bottom.
* Colour alone cannot separate categories with similar palettes, such as beaches and mountains (blue sky) or food and flowers (warm colours).
* Results are measured on a single benchmark of studio quality photos.

## Future Work

* Add texture and shape features (for example Local Binary Patterns, edge histograms) alongside colour
* Spatial colour features, such as histograms computed per image region
* Faster search for large collections with an approximate nearest neighbour index

## Dataset

Wang (Corel 1K) image database, as introduced in:
J. Z. Wang, J. Li, G. Wiederhold, "SIMPLIcity: Semantics sensitive Integrated Matching for Picture LIbraries," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 23, no. 9, pp. 947 to 963, 2001.

The images are not included in this repository; they are downloaded from a public mirror by `scripts/download_dataset.py`.
