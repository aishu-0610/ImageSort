"""
ImageSort web app.

    streamlit run app.py
"""

from collections import Counter

import cv2
import numpy as np
import streamlit as st

from src.clustering import cluster_images
from src.dataset import category_of, list_images
from src.evaluation import clustering_scores
from src.features import HSV_BINS, build_feature_matrix, extract_features_from_array
from src.preprocessing import load_image
from src.retrieval import search

COLLECTION_DIR = "data/corel1k"
SUBSET_DIR = "data/images"

st.set_page_config(page_title="ImageSort", layout="wide")


# --- Cached data -------------------------------------------------------------
# Features are computed once and reused across interactions.

@st.cache_data(show_spinner="Indexing the image collection...")
def load_index(folder):
    paths = list_images(folder)
    return paths, build_feature_matrix(paths)


def dominant_colours(features, count=5):
    """
    Turn the biggest histogram bins back into colours for display.
    Features are square rooted, so squaring gives the proportions back.
    """
    proportions = features ** 2
    h_bins, s_bins, v_bins = HSV_BINS
    colours = []
    for index in np.argsort(proportions)[::-1][:count]:
        h, s, v = np.unravel_index(index, HSV_BINS)
        # Centre of the bin, converted from HSV to RGB
        centre = np.uint8([[[(h + 0.5) * 180 / h_bins,
                             (s + 0.5) * 256 / s_bins,
                             (v + 0.5) * 256 / v_bins]]])
        r, g, b = cv2.cvtColor(centre, cv2.COLOR_HSV2RGB)[0, 0]
        colours.append((f"#{r:02x}{g:02x}{b:02x}", proportions[index]))
    return colours


def show_colour_swatches(features):
    swatches = "".join(
        f'<div style="display:inline-block;margin-right:8px;text-align:center">'
        f'<div style="width:48px;height:32px;background:{hex_code};border:1px solid #ccc;'
        f'border-radius:4px"></div><small>{share * 100:.0f}%</small></div>'
        for hex_code, share in dominant_colours(features)
    )
    st.markdown(swatches, unsafe_allow_html=True)


def show_image_grid(paths, captions, columns=5):
    for start in range(0, len(paths), columns):
        cols = st.columns(columns)
        for col, path, caption in zip(cols, paths[start:start + columns],
                                      captions[start:start + columns]):
            col.image(str(path), caption=caption, width="stretch")


# --- Page -----------------------------------------------------------------------

st.title("ImageSort")
st.caption("Content based image retrieval and organisation using HSV colour histograms")

paths, index_features = load_index(COLLECTION_DIR)
if not paths:
    st.error("Dataset not found. Run `python scripts/download_dataset.py` first.")
    st.stop()

search_tab, cluster_tab = st.tabs(["Search by image", "Browse clusters"])

# --- Search tab -------------------------------------------------------------------

with search_tab:
    st.write(f"Find the most similar images by colour among **{len(paths)}** Corel 1K photos.")
    top_k = st.slider("Number of results", 5, 20, 10)
    source = st.radio("Query image", ["Pick from the collection", "Upload your own"], horizontal=True)

    query_image, query_position = None, None
    if source == "Upload your own":
        uploaded = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            data = np.frombuffer(uploaded.read(), dtype=np.uint8)
            query_image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if query_image is None:
                st.error("Could not read that file as an image.")
    else:
        categories = sorted({category_of(p) for p in paths})
        chosen_category = st.selectbox("Category", categories, index=categories.index("bus"))
        options = [p for p in paths if category_of(p) == chosen_category]
        chosen = st.selectbox("Image", options, format_func=lambda p: p.stem)
        query_position = paths.index(chosen)
        query_image = load_image(chosen)

    if query_image is not None:
        query_features = extract_features_from_array(query_image)

        left, right = st.columns([1, 3])
        left.image(cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB), caption="Query", width=260)
        with right:
            st.markdown("**Dominant colours of the query**")
            show_colour_swatches(query_features)

        # Ask for one extra result so the query itself can be dropped
        positions, distances = search(query_features, index_features, top_k + 1)
        results = [(p, d) for p, d in zip(positions, distances) if p != query_position][:top_k]

        st.subheader(f"Top {top_k} similar images")
        result_paths = [paths[p] for p, _ in results]
        captions = [f"{paths[p].stem}  (distance {d:.2f})" for p, d in results]
        show_image_grid(result_paths, captions)

        if query_position is not None:
            query_category = category_of(paths[query_position])
            matches = sum(category_of(p) == query_category for p in result_paths)
            st.info(f"{matches} of {top_k} results are also **{query_category}** "
                    f"(precision {matches / top_k:.0%}).")

# --- Clusters tab -----------------------------------------------------------------

with cluster_tab:
    subset_paths, subset_features = load_index(SUBSET_DIR)
    st.write(f"K Means groups **{len(subset_paths)}** photos by colour, without knowing their categories.")
    k = st.slider("Number of clusters (K)", 2, 10, 5)

    _, labels = cluster_images(subset_features, k)
    scores = clustering_scores(labels, [category_of(p) for p in subset_paths])
    col_a, col_b = st.columns(2)
    col_a.metric("Purity", f"{scores['purity']:.2f}")
    col_b.metric("Adjusted Rand Index", f"{scores['adjusted_rand_index']:.2f}")

    for cluster in sorted(set(labels)):
        members = [p for p, lab in zip(subset_paths, labels) if lab == cluster]
        top_category, top_count = Counter(category_of(p) for p in members).most_common(1)[0]
        st.markdown(f"#### Cluster {cluster}: {len(members)} images, "
                    f"mostly {top_category} ({top_count}/{len(members)})")
        show_image_grid(members, [p.stem for p in members], columns=10)
