"""
Project4_IA.py - Python translation of project4_IA.m
======================================================

Steps 1-7 (grayscale -> smoothing -> threshold -> gradient/angle ->
rotation -> crop of the card) mirror project4_IA.m exactly.

Step 8 isolates the rank and the suit with a two-pass connected-component
LABELING algorithm built from the 4-/8-connectivity fundamentals and
resolved with a union-find (disjoint-set) structure, instead of a
single-seed conditional-dilation ("region growing") routine.

WHY THIS APPROACH (SAME REASONING AS project4_IA.m):
    Conditional dilation / region growing with a 3x3 structuring element
    grows a region by only 1 pixel per iteration and rescans the WHOLE
    image every iteration -> O(rows*cols*D) where D is the diameter (in
    pixels) of the object being grown. It also finds only ONE object per
    seed point, so a hand-picked seed is needed for the rank AND another
    one for the suit, for every card -> not reproducible/general.

    The two-pass + union-find labeling below finds ALL objects in a
    single, close-to-linear pass with no manual seed points.

CONCEPTS USED
-------------
4-connectivity: two foreground pixels belong to the same object only if
    they share an edge (North/South/East/West neighbors).
8-connectivity: two foreground pixels belong to the same object if they
    share an edge OR a corner (the 4-connectivity neighbors plus the four
    diagonal neighbors). 8-connectivity merges diagonally-touching ink
    strokes that 4-connectivity would report as separate objects (this
    matters for curved glyphs such as suit symbols).

TWO-PASS RASTER LABELING:
    Pass 1 scans the image once, top-to-bottom / left-to-right. For every
    foreground pixel it only looks at neighbors that have ALREADY been
    visited in that scan order ("causal" neighbors: North, West, and for
    8-connectivity also North-West and North-East):
      - no labeled causal neighbor      -> start a brand-new provisional
                                            label
      - one or more labeled neighbors   -> reuse the smallest one, and
                                            record that all the neighbor
                                            labels seen are equivalent
                                            (same physical object,
                                            discovered under different
                                            provisional numbers).
    Equivalences are resolved with a UNION-FIND (disjoint-set) structure:
      - find(x) walks parent pointers to the representative ("root") of
        x's equivalence class, compressing the path it walked so future
        look-ups are O(1).
      - union(a, b) attaches the smaller-rank tree under the larger one
        ("union by rank") to keep the trees shallow.
      Both operations are amortized O(alpha(N)) (inverse Ackermann),
      i.e. essentially constant time.
    Pass 2 replaces every provisional label with the canonical (root)
    label of its equivalence class - a single vectorized indexing
    operation.

COMPLEXITY: Pass 1 is O(rows*cols). Resolving equivalences is O(next_
label * alpha(N)). Pass 2 and the statistics pass are vectorized
O(rows*cols). The whole thing is linear in the number of pixels and
performed ONCE, regardless of how large or how many objects are present.

ASSUMPTIONS (same as project4_IA.m):
    A1) The card has already been rotated upright and cropped tightly to
        its white body (steps 1-7). Any black background pixels have
        therefore been removed; the only dark pixels left inside the crop
        are printed ink (rank, suit, pips, etc.).
    A2) binary_threshold(...) assigns 1 to bright (card paper) pixels and
        0 to dark (ink) pixels, so the ink glyphs are the BACKGROUND
        class of binary_card. We invert the corner crop (~binary_card)
        before labeling so that ink becomes the foreground/object class.
    A3) Standard playing cards print the rank and suit together in an
        "index" box in the top-left corner, and, because of the card's
        180-degree point symmetry, an identical index (upside down) in
        the bottom-right corner. The rotation correction only resolves
        orientation up to 180 degrees (edge orientation repeats every 180
        degrees), so we do not know in advance whether the card ended up
        right-side up or upside down. We therefore test BOTH corners and
        keep whichever one yields a sensible pair of glyphs.
    A4) The index box occupies roughly the top-left CORNER_W_RATIO x
        CORNER_H_RATIO fraction of the card's width/height. These ratios
        are tunable constants inside isolate_rank_suit().
    A5) Inside the index box, the rank glyph is printed above the suit
        glyph, so once both are isolated, the one with the smaller row
        coordinate is the rank and the other is the suit.
    A6) Connected components smaller than a noise floor, larger than the
        plausible glyph size, or touching the outer edge of the index box
        (likely cut off, or the card's rounded corner) are discarded
        before picking the rank/suit pair.
"""

import os
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import convolve2d, find_peaks
from scipy.ndimage import map_coordinates, binary_erosion, binary_dilation


# ========================= ORIGINAL PIPELINE FUNCTIONS =========================
# (Direct translation of the steps 1-7 helpers from project4_IA.m - grayscale,
#  smoothing, threshold, gradient, rotation, flood-fill crop.)

def convert_to_grayscale(image_array):
    image_array = np.asarray(image_array)

    if image_array.ndim == 2 or image_array.shape[-1] == 1:
        return image_array.astype(float)

    R = image_array[:, :, 0].astype(float)
    G = image_array[:, :, 1].astype(float)
    B = image_array[:, :, 2].astype(float)

    return 0.2989 * R + 0.5870 * G + 0.1140 * B


def smooth_by_integration(image_array):
    image_array = image_array.astype(float)
    kernel = np.ones((3, 3)) / 9.0
    return convolve2d(image_array, kernel, mode='same', boundary='symm')


def _otsu_threshold(histogram):
    """Fallback used when the histogram does not show two resolvable
    peaks at all (Otsu maximizes between-class variance; it needs no
    peak detection, just cumulative sums)."""

    x = np.arange(256, dtype=float)
    eps = np.finfo(float).eps

    cum_w = np.cumsum(histogram)
    cum_mean = np.cumsum(histogram * x)
    total_mean = cum_mean[-1]

    w0 = cum_w
    w1 = 1.0 - cum_w
    mu0 = cum_mean / (w0 + eps)
    mu1 = (total_mean - cum_mean) / (w1 + eps)

    between_class_var = w0 * w1 * (mu0 - mu1) ** 2
    t = int(np.argmax(between_class_var))

    return float(t), np.array([mu0[t], mu1[t]]), np.array([0.0, 0.0])


def gaussian_threshold(I, min_peak_separation=40, prominence_fraction=0.002):
    """Robust bimodal threshold between the (darker) background and the
    (brighter) card paper.

    WHY THE OLD "TWO-GAUSSIAN EM FIT SEEDED FROM THE TWO TALLEST BINS"
    APPROACH FAILED ON REAL PHOTOS:
    For the flat, uniformly black synthetic backgrounds in the original
    .tif test images, the intensity histogram really only has two narrow
    humps, so grabbing the tallest bin, blanking out a +/-20 window
    around it, and taking the next tallest bin gave one seed per cluster.

    A real photograph of a card on a wrinkled/unevenly lit background
    produces a background histogram that is itself WIDE and MULTI-MODAL
    (several local bumps from shadows, folds and highlights) and usually
    has far more pixels than the card. The old heuristic's narrow +/-20
    exclusion window is tiny compared to that spread, so the "second
    tallest bin" is very often just ANOTHER LOCAL BUMP OF THE SAME
    BACKGROUND CLUSTER, not the card. Seeding the 2-Gaussian EM fit with
    two background sub-modes makes it converge to two background
    populations, so the reported threshold ends up in the middle of the
    background instead of at the true light/dark transition (this is
    exactly the "estimate gives ~125 instead of ~180" symptom). Testing
    showed that even re-seeding the EM with the CORRECT means does not
    reliably fix it either: the background is not actually Gaussian, so
    its long tail "steals" probability mass from the thinner card
    cluster during the EM updates and drags its fitted mean back down.

    FIX: don't fit Gaussians at all for the threshold decision. Instead:
      1) Find every genuine local maximum of the (smoothed) histogram
         using peak PROMINENCE (not just "tallest bin"), so small bumps
         inside a broad cluster are not mistaken for a separate cluster.
      2) Call the tallest peak the background mode.
      3) Among peaks at least `min_peak_separation` intensity levels
         away from it, pick the BRIGHTEST one as the card mode - this
         directly encodes the same assumption already used everywhere
         else in this pipeline (binary_threshold marks pixels ABOVE the
         threshold as card), instead of just "second tallest".
      4) The threshold is the deepest valley of the histogram between
         those two peaks - i.e. exactly the point a human reading the
         histogram would call "where the two distributions meet".
    If fewer than two resolvable peaks are found at all, fall back to
    Otsu's method (also peak-free, robust to a merged/low-contrast
    histogram, though less precise than a clear valley).

    Returns
    -------
    threshold : float
    mu        : [background_peak, card_peak] (histogram bin positions)
    sigma     : [background_spread, card_spread] (diagnostic only; the
                population std. dev. on each side of the threshold)
    """
    pixels = I.ravel().astype(float)

    idx = np.clip(np.round(pixels).astype(int), 0, 255)
    histogram = np.bincount(idx, minlength=256).astype(float)
    histogram /= histogram.sum()

    x = np.arange(256, dtype=float)

    # Wider smoothing than a plain 5-tap average: real (JPEG) photo
    # histograms are noisier/more jagged than clean synthetic ones.
    smooth_hist = np.convolve(histogram, np.ones(9) / 9, mode='same')

    peak_idx, _ = find_peaks(smooth_hist, prominence=prominence_fraction * smooth_hist.max())

    if peak_idx.size < 2:
        return _otsu_threshold(histogram)

    heights = smooth_hist[peak_idx]
    bg_peak = int(peak_idx[np.argmax(heights)])

    candidates = [int(pk) for pk in peak_idx if abs(int(pk) - bg_peak) >= min_peak_separation]
    if not candidates:
        # No peak is far enough away; relax and use whatever is left
        # rather than failing outright.
        candidates = [int(pk) for pk in peak_idx if pk != bg_peak]

    if not candidates:
        return _otsu_threshold(histogram)

    card_peak = max(candidates)  # brightest sufficiently-separated cluster

    lo, hi = sorted((bg_peak, card_peak))
    threshold = float(lo + int(np.argmin(smooth_hist[lo:hi + 1])))

    mu = np.array([float(bg_peak), float(card_peak)])

    eps = np.finfo(float).eps
    below = x <= threshold
    above = ~below
    w_below = histogram[below].sum()
    w_above = histogram[above].sum()
    sigma_below = np.sqrt(np.sum(histogram[below] * (x[below] - bg_peak) ** 2) / (w_below + eps))
    sigma_above = np.sqrt(np.sum(histogram[above] * (x[above] - card_peak) ** 2) / (w_above + eps))
    sigma = np.array([sigma_below, sigma_above])

    return threshold, mu, sigma


def binary_threshold(image_array, threshold):
    image_array = image_array.astype(float)
    binary_image = np.zeros_like(image_array)
    binary_image[image_array > threshold] = 1
    return binary_image


def connected_components(BW, connectivity=8):
    """Flood-fill (BFS) connected-component labeling, used only to find the
    single largest blob (the card) during cropping. Already O(rows*cols)."""

    BW = BW.astype(bool)
    rows, cols = BW.shape

    if connectivity == 8:
        neighbors = [(-1, -1), (-1, 0), (-1, 1),
                     (0, -1), (0, 1),
                     (1, -1), (1, 0), (1, 1)]
    elif connectivity == 4:
        neighbors = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    else:
        raise ValueError('Connectivity must be either 4 or 8.')

    labels = np.zeros((rows, cols), dtype=int)
    num_components = 0
    areas = []
    bbox = []

    for r in range(rows):
        for c in range(cols):

            if BW[r, c] and labels[r, c] == 0:

                num_components += 1
                queue = deque([(r, c)])
                labels[r, c] = num_components

                r_min = r_max = r
                c_min = c_max = c
                area = 0

                while queue:
                    rr, cc = queue.popleft()
                    area += 1

                    r_min = min(r_min, rr); r_max = max(r_max, rr)
                    c_min = min(c_min, cc); c_max = max(c_max, cc)

                    for dr, dc in neighbors:
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if BW[nr, nc] and labels[nr, nc] == 0:
                                labels[nr, nc] = num_components
                                queue.append((nr, nc))

                areas.append(area)
                bbox.append([c_min, r_min, c_max - c_min + 1, r_max - r_min + 1])

    return labels, num_components, np.array(areas), np.array(bbox)


def crop_largest_component(I, BW):
    labels, num_components, areas, boxes = connected_components(BW, 8)

    if num_components == 0:
        raise ValueError('No connected components found.')

    largest_idx = int(np.argmax(areas)) + 1  # labels are 1-based
    bbox = boxes[largest_idx - 1]

    x, y, w, h = bbox
    cropped_image = I[y:y + h, x:x + w]
    card_mask = labels[y:y + h, x:x + w] == largest_idx

    return cropped_image, card_mask, bbox


def image_gradient(image_array):
    image_array = image_array.astype(float)

    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=float)
    Ky = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=float)

    padded_image = symmetric_padding(image_array)

    Gx = convolve2d(padded_image, Kx, mode='valid')
    Gy = convolve2d(padded_image, Ky, mode='valid')

    G = np.sqrt(Gx ** 2 + Gy ** 2)
    Angle = np.arctan2(Gy, Gx)

    return G, Angle, Gx, Gy


def symmetric_padding(I):
    # NOTE: despite the name (kept for parity with project4_IA.m), this is
    # edge-replication padding, not mirror/reflect padding.
    return np.pad(I, 1, mode='edge')


def estimate_card_angle(G, Angle):
    angle_deg = Angle * 180.0 / np.pi
    edge_angle = np.mod(angle_deg, 180.0)

    weights = G.ravel()
    edge_angle = edge_angle.ravel()

    valid = weights > 0.1 * np.max(weights)
    edge_angle = edge_angle[valid]
    weights = weights[valid]

    bins = np.clip(np.floor(edge_angle).astype(int), 0, 179)

    histogram = np.zeros(180)
    np.add.at(histogram, bins, weights)

    idx = int(np.argmax(histogram))
    theta_deg = idx + 0.5
    theta = theta_deg * np.pi / 180.0

    return theta, theta_deg


def rotate_image(I, angle_deg):
    original_dtype = I.dtype
    I = I.astype(float)

    theta = angle_deg * np.pi / 180.0
    rows, cols = I.shape

    new_rows = int(np.ceil(abs(rows * np.cos(theta)) + abs(cols * np.sin(theta))))
    new_cols = int(np.ceil(abs(cols * np.cos(theta)) + abs(rows * np.sin(theta))))

    cx = (cols - 1) / 2.0
    cy = (rows - 1) / 2.0
    new_cx = (new_cols - 1) / 2.0
    new_cy = (new_rows - 1) / 2.0

    X, Y = np.meshgrid(np.arange(new_cols), np.arange(new_rows))
    X_shift = X - new_cx
    Y_shift = Y - new_cy

    X_original = np.cos(theta) * X_shift + np.sin(theta) * Y_shift + cx
    Y_original = -np.sin(theta) * X_shift + np.cos(theta) * Y_shift + cy

    rotated = map_coordinates(I, [Y_original, X_original], order=1,
                               mode='constant', cval=0.0)

    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        rotated = np.clip(np.round(rotated), info.min, info.max).astype(original_dtype)

    return rotated


# ========================= FAST CONNECTED-COMPONENT LABELING =========================

def uf_find(parent, x):
    """Iterative find with path compression (no recursion -> no call
    overhead, no risk of exceeding the recursion limit on long chains).
    `parent` is mutated in place (Python lists are passed by reference)."""

    root = x
    while parent[root] != root:
        root = parent[root]

    while parent[x] != root:
        next_node = parent[x]
        parent[x] = root
        x = next_node

    return root


def uf_union(parent, rank_uf, a, b):
    """Union by rank: attach the shallower tree under the deeper one so
    tree height (and therefore find() cost) stays small even before path
    compression kicks in."""

    ra = uf_find(parent, a)
    rb = uf_find(parent, b)

    if ra == rb:
        return

    if rank_uf[ra] < rank_uf[rb]:
        parent[ra] = rb
    elif rank_uf[ra] > rank_uf[rb]:
        parent[rb] = ra
    else:
        parent[rb] = ra
        rank_uf[ra] += 1


def component_stats(labels, num_components):
    """Area / bounding box / centroid for every label, computed with
    np.bincount / np.minimum.at / np.maximum.at so the whole pass is
    vectorized (O(rows*cols), no explicit per-pixel loop)."""

    if num_components == 0:
        return []

    rows, cols = labels.shape
    R, C = np.indices((rows, cols))

    idx = labels.ravel()
    valid = idx > 0
    idx = idx[valid] - 1  # zero-based component index
    Rv = R.ravel()[valid]
    Cv = C.ravel()[valid]

    areas = np.bincount(idx, minlength=num_components)

    r_min = np.full(num_components, rows, dtype=float)
    r_max = np.full(num_components, -1, dtype=float)
    c_min = np.full(num_components, cols, dtype=float)
    c_max = np.full(num_components, -1, dtype=float)
    r_sum = np.zeros(num_components)
    c_sum = np.zeros(num_components)

    np.minimum.at(r_min, idx, Rv)
    np.maximum.at(r_max, idx, Rv)
    np.minimum.at(c_min, idx, Cv)
    np.maximum.at(c_max, idx, Cv)
    np.add.at(r_sum, idx, Rv)
    np.add.at(c_sum, idx, Cv)

    stats = []
    for n in range(num_components):
        area = int(areas[n])
        bbox = [int(c_min[n]), int(r_min[n]),
                int(c_max[n] - c_min[n] + 1), int(r_max[n] - r_min[n] + 1)]  # [x, y, w, h]
        centroid = [c_sum[n] / area, r_sum[n] / area]  # [x, y]
        stats.append({'Area': area, 'BoundingBox': bbox, 'Centroid': centroid})

    return stats


def label_components(BW, connectivity=8):
    """Two-pass connected-component labeling using union-find.

    Pass 1 (causal-neighbor scan) assigns provisional labels and records
    equivalences; a union-find structure resolves those equivalences;
    Pass 2 relabels (vectorized) with the canonical component ids.
    """

    if connectivity not in (4, 8):
        raise ValueError('connectivity must be 4 or 8.')

    BW = BW.astype(bool)
    rows, cols = BW.shape

    provisional = np.zeros((rows, cols), dtype=int)

    # Upper bound on how many provisional labels we could ever need: one
    # per foreground pixel. Preallocating avoids the costly, repeated
    # list growth that slows loops down.
    max_labels = int(np.count_nonzero(BW)) + 1
    parent = list(range(max_labels))
    rank_uf = [0] * max_labels
    next_label = 0

    # --- Pass 1: provisional labeling using only causal neighbors -------
    for r in range(rows):
        for c in range(cols):

            if not BW[r, c]:
                continue

            neighbor_labels = []

            # North
            if r > 0 and provisional[r - 1, c] > 0:
                neighbor_labels.append(provisional[r - 1, c])

            # West
            if c > 0 and provisional[r, c - 1] > 0:
                neighbor_labels.append(provisional[r, c - 1])

            if connectivity == 8:
                # North-West
                if r > 0 and c > 0 and provisional[r - 1, c - 1] > 0:
                    neighbor_labels.append(provisional[r - 1, c - 1])
                # North-East
                if r > 0 and c < cols - 1 and provisional[r - 1, c + 1] > 0:
                    neighbor_labels.append(provisional[r - 1, c + 1])

            if not neighbor_labels:
                next_label += 1
                provisional[r, c] = next_label
            else:
                min_label = min(neighbor_labels)
                provisional[r, c] = min_label
                for lbl in neighbor_labels:
                    uf_union(parent, rank_uf, min_label, lbl)

    if next_label == 0:
        labels = np.zeros((rows, cols), dtype=int)
        return labels, 0, component_stats(labels, 0)

    # --- Resolve every provisional label to its equivalence-class root --
    roots = np.zeros(next_label + 1, dtype=int)
    for L in range(1, next_label + 1):
        roots[L] = uf_find(parent, L)

    # Compact arbitrary root ids into 1..num_components
    unique_roots, remap_idx = np.unique(roots[1:], return_inverse=True)
    num_components = len(unique_roots)

    remap = np.zeros(next_label + 1, dtype=int)
    remap[1:] = remap_idx + 1

    # --- Pass 2: vectorized relabeling -----------------------------------
    labels = np.zeros((rows, cols), dtype=int)
    fg = provisional > 0
    labels[fg] = remap[provisional[fg]]

    stats = component_stats(labels, num_components)

    return labels, num_components, stats


def label_to_rgb(labels):
    """Small helper (not part of the detection algorithm) to visualize
    distinct components with distinct colors."""

    palette = np.array([
        [0.90, 0.10, 0.10],
        [0.10, 0.70, 0.90],
        [0.95, 0.80, 0.10],
        [0.20, 0.80, 0.20],
        [0.70, 0.20, 0.90],
        [0.95, 0.45, 0.10],
        [0.10, 0.40, 0.90],
        [0.60, 0.60, 0.60],
    ])

    rows, cols = labels.shape
    rgb = np.zeros((rows, cols, 3))

    num = int(labels.max())
    for n in range(1, num + 1):
        color = palette[(n - 1) % palette.shape[0]]
        rgb[labels == n] = color

    return rgb


def crop_component(gray_img, st, pad):
    """Crops the grayscale patch corresponding to one component's bounding
    box, with a small margin ("pad" pixels) kept within image bounds."""

    rows, cols = gray_img.shape
    x, y, w, h = st['BoundingBox']

    r1 = max(0, y - pad)
    r2 = min(rows, y + h + pad)
    c1 = max(0, x - pad)
    c2 = min(cols, x + w + pad)

    return gray_img[r1:r2, c1:c2]


def crop_component_union(gray_img, stats_list, pad):
    """Crops a single patch that tightly bounds ALL given components, with
    a small margin. Used for multi-glyph ranks such as "10", where the
    digits "1" and "0" are two separate connected components that must be
    merged into one rank image (see A7 in isolate_rank_suit)."""

    rows, cols = gray_img.shape

    x_min = min(st['BoundingBox'][0] for st in stats_list)
    y_min = min(st['BoundingBox'][1] for st in stats_list)
    x_max = max(st['BoundingBox'][0] + st['BoundingBox'][2] - 1 for st in stats_list)
    y_max = max(st['BoundingBox'][1] + st['BoundingBox'][3] - 1 for st in stats_list)

    r1 = max(0, y_min - pad)
    r2 = min(rows, y_max + 1 + pad)
    c1 = max(0, x_min - pad)
    c2 = min(cols, x_max + 1 + pad)

    return gray_img[r1:r2, c1:c2]


def isolate_rank_suit(gray_card, binary_card, connectivity=8):
    """Locates the rank and suit glyphs in the card's index corner using
    fast connected-component labeling (see assumptions A1-A7 in the
    module docstring).

    A7) Multi-character ranks ("10") print as TWO separate ink glyphs
        ("1" and "0") stacked above the single suit glyph, instead of one
        rank glyph. Rather than assuming a fixed count of exactly 2 valid
        components, we always treat the single BOTTOMMOST valid component
        as the suit (A5) and merge EVERY OTHER valid component into one
        rank crop (crop_component_union). This works unchanged for 1 and
        2+ -character ranks alike, since "everything above the suit" is
        exactly 1 component for "A".."9","J","Q","K" and 2 components for
        "10".
    """

    rows, cols = binary_card.shape

    # --- A4: index-box size as a fraction of the card -------------------
    # Widened from an earlier 0.24 x 0.34: a two-character rank ("10")
    # needs more horizontal room, and this also keeps single-character
    # glyphs safely clear of the INNER_MARGIN check below instead of
    # landing flush against the ROI's right/bottom edge.
    CORNER_W_RATIO = 0.28
    CORNER_H_RATIO = 0.38

    corner_w = max(10, round(CORNER_W_RATIO * cols))
    corner_h = max(10, round(CORNER_H_RATIO * rows))

    # --- A3: try both diagonal corners (180-degree ambiguity) ----------
    tl_binary = binary_card[0:corner_h, 0:corner_w]
    tl_gray = gray_card[0:corner_h, 0:corner_w]

    br_binary = np.flipud(np.fliplr(binary_card[rows - corner_h:rows, cols - corner_w:cols]))
    br_gray = np.flipud(np.fliplr(gray_card[rows - corner_h:rows, cols - corner_w:cols]))

    candidates = [
        {'binary': tl_binary, 'gray': tl_gray, 'name': 'top-left'},
        {'binary': br_binary, 'gray': br_gray, 'name': 'bottom-right'},
    ]

    # --- A6: plausible glyph size, noise floor --------------------------
    # max_area is intentionally tight (real single glyphs are small): it
    # is what lets us reject the printed index-box border/frame line as
    # "not a glyph" even when it is not literally touching our ROI edge.
    min_area = max(8, round(0.0015 * corner_w * corner_h))
    max_area = round(0.12 * corner_w * corner_h)

    # Margins (not just "== 0") for the border-touch test below, since
    # the 1-pixel erosion used to break accidental JPEG-compression
    # bridges (see EROSION note) shrinks every component by ~1 pixel on
    # each side. The two margins are intentionally asymmetric:
    #   - OUTER (left/top) edges of the corner box are the card's own
    #     physical top-left corner, where the rotation/crop step can
    #     leave a thin seam of interpolation/antialiasing pixels that
    #     register as "ink". A larger margin robustly rejects that seam.
    #   - INNER (right/bottom) edges are just our arbitrary ROI cutoff
    #     (A4), not a physical card feature, so real glyphs may
    #     legitimately end only 1 pixel from it; a small margin there
    #     avoids rejecting them while max_area/min_area still catch
    #     anything genuinely fused with the printed border frame.
    OUTER_MARGIN = 3
    INNER_MARGIN = 1

    # A6 (continued): reject hairline fragments of the printed index-box
    # border/frame line. Erosion+dilation (opening, see below) breaks the
    # thin line into a chain of small, disconnected islands that can
    # otherwise pass both the area and border-touch checks. Every real
    # glyph stroke (digit or suit) is much thicker than a 1-3px printed
    # rule line in its narrowest dimension, so this is a safe filter.
    MIN_GLYPH_THICKNESS = 8
    MAX_GLYPH_ASPECT = 6.0   # reject long thin index-box border fragments
    ALIGN_TOLERANCE = 1.2    # how far off the suit's centre a rank glyph may sit

    best_score = -1
    best_k = 0
    best_valid_idx = []
    best_labels = np.zeros((corner_h, corner_w), dtype=int)
    best_stats = []
    best_gray = candidates[0]['gray']
    best_ink_mask = np.zeros((corner_h, corner_w), dtype=bool)
    raw_num_components = [0, 0]

    for k, cand in enumerate(candidates):

        # --- A2: invert so dark ink becomes the foreground object ------
        ink_mask = ~cand['binary'].astype(bool)

        # OPENING (erosion followed by dilation by the same amount): real
        # photographs have JPEG-compression blur/anti-aliasing that can
        # bridge a 1-pixel gap between a glyph and the printed index-box
        # border line right next to it, fusing them into a single
        # connected component that then gets (correctly) rejected as
        # "touches the border" - silently discarding the glyph along with
        # the border. Erosion alone severs such thin bridges, but it also
        # shrinks every surviving component, including thin curved
        # fragments of that same frame line, enough to dodge the max_area
        # check; dilating back by the same amount restores genuine glyphs
        # to ~their original size (so max_area/MIN_GLYPH_THICKNESS stay
        # meaningful) while thin line segments that eroded away completely
        # stay gone.
        struct = np.ones((3, 3), dtype=bool)
        ink_mask_opened = binary_dilation(
            binary_erosion(ink_mask, structure=struct, iterations=1),
            structure=struct, iterations=1)

        labels_k, num_k, stats_k = label_components(ink_mask_opened, connectivity)
        raw_num_components[k] = num_k

        valid_idx = []
        for n in range(num_k):
            x, y, w, h = stats_k[n]['BoundingBox']
            touches_border = (x < OUTER_MARGIN) or (y < OUTER_MARGIN) or \
                              (x + w > corner_w - INNER_MARGIN) or (y + h > corner_h - INNER_MARGIN)
            too_thin = min(w, h) < MIN_GLYPH_THICKNESS
            # A fragment of the printed index-box border is a long thin line.
            # It survives the thickness test but no printed glyph is that
            # elongated, so the aspect ratio rejects it.
            too_long = max(w, h) > MAX_GLYPH_ASPECT * min(w, h)

            if min_area <= stats_k[n]['Area'] <= max_area and not touches_border \
                    and not too_thin and not too_long:
                valid_idx.append(n)

        score = len(valid_idx)

        if score > best_score:
            best_score = score
            best_k = k
            best_valid_idx = valid_idx
            best_labels = labels_k
            best_stats = stats_k
            best_gray = cand['gray']
            best_ink_mask = ink_mask_opened

    used_corner = candidates[best_k]['name']

    if best_score < 2:
        print(f"Warning: only {best_score} plausible glyph(s) found in the "
              f"{used_corner} corner; returning best guess.")

    pad = 2
    rank_crop = None
    suit_crop = None
    num_rank_glyphs = 0

    if len(best_valid_idx) >= 2:
        # --- A5: suit = single bottommost valid component --------------
        suit_idx = max(best_valid_idx, key=lambda i: best_stats[i]['BoundingBox'][1])

        # The rank and the suit are printed as a vertical stack in the index,
        # so a real rank glyph sits roughly above the suit. Anything far to
        # the side is part of the index-box border or a pip bleeding in from
        # the card face, and merging it into the rank ruins the crop.
        suit_box = best_stats[suit_idx]['BoundingBox']
        suit_centre = suit_box[0] + suit_box[2] / 2.0
        max_offset = ALIGN_TOLERANCE * suit_box[2]

        rank_idx_list = []
        for i in best_valid_idx:
            if i == suit_idx:
                continue
            box = best_stats[i]['BoundingBox']
            if abs((box[0] + box[2] / 2.0) - suit_centre) <= max_offset:
                rank_idx_list.append(i)

        suit_crop = crop_component(best_gray, best_stats[suit_idx], pad)
        # --- A7: rank = union of every other valid component -----------
        rank_crop = crop_component_union(best_gray, [best_stats[i] for i in rank_idx_list], pad)
        num_rank_glyphs = len(rank_idx_list)

    elif len(best_valid_idx) == 1:
        # Only one glyph found - best guess: treat it as the rank.
        rank_crop = crop_component(best_gray, best_stats[best_valid_idx[0]], pad)
        num_rank_glyphs = 1

    # --- 4- vs 8-connectivity comparison on the winning corner ----------
    alt_connectivity = 4 if connectivity == 8 else 8
    _, alt_num, _ = label_components(best_ink_mask, alt_connectivity)

    info = {
        'used_corner': used_corner,
        'connectivity': connectivity,
        'raw_num_components': raw_num_components[best_k],
        'alt_connectivity': alt_connectivity,
        'alt_num_components': alt_num,
        'num_valid': best_score,
        'num_rank_glyphs': num_rank_glyphs,
        'labels': best_labels,
        'stats': best_stats,
        'ink_mask': best_ink_mask,
    }

    return rank_crop, suit_crop, info


# ================================ MAIN SCRIPT ================================

# ==============================================================================
#  ADDITIONS BY LAVNEET HORA
#  ---------------------------------------------------------------------------
#  1. select_input_image()      - webcam / file-path menu required by the spec
#  2. largest_component_mask()  - isolate the card blob BEFORE measuring angle
#  3. estimate_angle_min_area() - minimum-area rotation search (replaces the
#                                 gradient-histogram estimate as the correction
#                                 actually applied; see report for measurements)
#  4. build_templates() / classify_glyph()
#                               - name the rank and suit from the isolated
#                                 glyphs, which the original pipeline produced
#                                 but never identified
# ==============================================================================

RANK_LABELS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']

SUIT_GLYPHS = {
    'Hearts':   '♥',
    'Spades':   '♠',
    'Diamonds': '♦',
    'Clubs':    '♣',
}

# Several fonts are used per label so the matcher is not tied to one typeface.
# These ship with matplotlib, so no download is needed and results reproduce.
TEMPLATE_FONTS = [
    'DejaVuSans-Bold.ttf',
    'DejaVuSans.ttf',
    'DejaVuSerif-Bold.ttf',
    'DejaVuSansMono-Bold.ttf',
]

GLYPH_GRID = 32          # every glyph is compared on a 32x32 grid
WEAK_MATCH = 0.30        # below this the result is reported as uncertain


def select_input_image():
    """Ask the user for a webcam capture or a file path. Returns an array or None.

    The project specification requires the script to present exactly these two
    options, and the image is the only thing the user is asked for.
    """
    print('=' * 36)
    print('       IMAGE INPUT SELECTION')
    print('=' * 36)
    print('1. Capture image using webcam')
    print('2. Load image from file path')

    while True:
        option = input('Select an option (1 or 2): ').strip()
        if option == '1':
            return capture_from_webcam()
        if option == '2':
            return load_image_from_path()
        print('Please enter 1 or 2.')


def capture_from_webcam():
    """Open the default camera, show a live preview, capture one frame."""
    try:
        import cv2
    except ImportError:
        print('\nWebcam capture needs OpenCV, which is not installed.')
        print('Install it with:  pip install opencv-python')
        return None

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print('\nCould not open the webcam. Check that no other application is '
              'using it and that camera access is allowed for your terminal.')
        return None

    print('\nCamera is ready.')
    print('Position the card in frame, then press SPACE to capture (ESC cancels).')

    captured = None
    window = 'Webcam  -  SPACE captures, ESC cancels'
    while True:
        ok, frame = camera.read()
        if not ok:
            print('Lost the camera feed.')
            break
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:                      # ESC
            break
        if key == 32:                      # SPACE
            captured = frame.copy()
            print('Image captured successfully.')
            break

    camera.release()
    cv2.destroyAllWindows()

    if captured is None:
        return None
    return np.array(captured[:, :, ::-1])  # OpenCV gives BGR, the rest expects RGB


def load_image_from_path():
    """Prompt for a path and read the image there."""
    path = input('Image path: ').strip().strip('"').strip("'")
    if not os.path.isfile(path):
        print(f'No file found at: {path}')
        return None
    try:
        return np.array(Image.open(path))
    except OSError:
        print(f'That file is not a readable image: {path}')
        return None


def largest_component_mask(binary_image):
    """Return a boolean mask of the single largest bright blob: the card.

    Isolating the card before the angle is measured matters. On Testimage1.jpeg
    the thresholded image contains a second blob of 62023 pixels (a bright patch
    of background) next to the card's 95122, and an angle measured over both
    together is meaningless.
    """
    labels, num_components, areas, bbox = connected_components(binary_image, 8)
    if num_components == 0:
        return None
    biggest = int(np.argmax(areas)) + 1
    return labels == biggest


def rotate_with_pil(image, angle_deg, nearest=False):
    """Rotate counter-clockwise, growing the canvas so no corner is clipped."""
    pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    resample = Image.NEAREST if nearest else Image.BILINEAR
    turned = pil.rotate(angle_deg, resample=resample, expand=True, fillcolor=0)
    return np.asarray(turned).astype(float)


def estimate_angle_min_area(mask, coarse_step=1.0, fine_step=0.1):
    """Find the rotation that squares the card up, by minimising its bounding box.

    A card is a rectangle, so the box drawn around it is smallest exactly when
    its edges are parallel to the image axes. Sweeping the rotation and keeping
    the angle with the smallest box therefore recovers the tilt using nothing
    but rotation and a min/max.

    Only 0-90 degrees is searched because a rectangle repeats every 90 degrees.
    Searching over the rotation that is actually applied also sidesteps every
    sign-convention question: whatever wins here is the angle to use.
    """
    # The angle does not need full resolution, and a full-size rotation per
    # candidate angle is wasteful. Subsampling to roughly 400 px on the long
    # side was measured to move the answer by at most 0.7 degrees.
    step = max(1, max(mask.shape) // 400)
    search_mask = mask[::step, ::step]

    source = Image.fromarray((search_mask * 255).astype(np.uint8))

    def box_area(angle):
        turned = np.asarray(source.rotate(angle, resample=Image.NEAREST,
                                          expand=True, fillcolor=0)) > 127
        rows, cols = np.nonzero(turned)
        return (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)

    coarse = min(np.arange(0.0, 90.0, coarse_step), key=box_area)
    fine = min(np.arange(coarse - coarse_step, coarse + coarse_step + fine_step / 2,
                         fine_step), key=box_area)
    return float(fine)


def _tight_crop(mask):
    """Trim a boolean mask to its bounding box."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    return mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _render_glyph(text, font_file, size=160):
    """Draw one character (or '10') and return it as a tight boolean ink mask."""
    from PIL import ImageDraw, ImageFont
    import matplotlib

    font_dir = os.path.join(os.path.dirname(matplotlib.__file__),
                            'mpl-data', 'fonts', 'ttf')
    font = ImageFont.truetype(os.path.join(font_dir, font_file), size)
    canvas = Image.new('L', (size * 4, size * 3), 255)
    ImageDraw.Draw(canvas).text((size, size), text, font=font, fill=0)
    return _tight_crop(np.array(canvas) < 128)


def _normalize_glyph(mask, grid=GLYPH_GRID):
    """Resample a tight ink mask onto a fixed square grid.

    Stretching to a square deliberately discards aspect ratio. Keeping it was
    measured to be worse: it rescues narrow glyphs like 'J' but then confuses
    the wide '10' with '8'.
    """
    resized = Image.fromarray((mask * 255).astype(np.uint8)).resize(
        (grid, grid), Image.BILINEAR)
    return np.asarray(resized, dtype=float) / 255.0


def build_templates():
    """Build the rank and suit template banks, one entry per label per font."""
    rank_bank = {}
    for label in RANK_LABELS:
        rank_bank[label] = [_normalize_glyph(_render_glyph(label, font))
                            for font in TEMPLATE_FONTS]

    suit_bank = {}
    for label, glyph in SUIT_GLYPHS.items():
        suit_bank[label] = [_normalize_glyph(_render_glyph(glyph, font))
                            for font in TEMPLATE_FONTS]

    return rank_bank, suit_bank


def classify_glyph(gray_crop, template_bank):
    """Name an isolated glyph by best overlap against the template bank.

    Returns (label, score). The score is intersection-over-union on the 32x32
    grid, so it also works as a confidence: on the provided test set correct
    matches score 0.42 to 0.95, while a crop containing the wrong thing scores
    below 0.2.
    """
    if gray_crop is None:
        return None, 0.0

    pixels = np.asarray(gray_crop, dtype=float)
    ink = _tight_crop(pixels < (pixels.min() + pixels.max()) / 2.0)
    if ink is None:
        return None, 0.0

    query = _normalize_glyph(ink)

    def overlap(a, b):
        union = np.maximum(a, b).sum()
        return np.minimum(a, b).sum() / union if union > 0 else 0.0

    scores = {label: max(overlap(query, t) for t in templates)
              for label, templates in template_bank.items()}
    best = max(scores, key=scores.get)
    return best, scores[best]


def main():
    # ------------------------------------------------------------------
    # 1. Acquire the input image (webcam or file path)
    # ------------------------------------------------------------------
    img_array = select_input_image()
    if img_array is None:
        print('\nNo image was provided. Stopping.')
        return

    # ------------------------------------------------------------------
    # 2. Grayscale, 3x3 smoothing, automatic threshold, binary image
    # ------------------------------------------------------------------
    gray = convert_to_grayscale(img_array)
    I_smooth = smooth_by_integration(gray)
    threshold_I, mu_I, sigma_I = gaussian_threshold(I_smooth)
    binary_image = binary_threshold(I_smooth, threshold_I)

    # ------------------------------------------------------------------
    # 3. Isolate the card, then straighten it
    #
    #    The card blob is extracted BEFORE the angle is measured, because a
    #    second bright blob in the background otherwise corrupts the estimate.
    #    The gradient-orientation estimate is still computed and reported so
    #    the two methods can be compared, but the minimum-area search is what
    #    is applied: on the provided test set the gradient estimate left up to
    #    36 degrees of residual tilt, which pushed background into the index
    #    corner and broke the glyph isolation.
    # ------------------------------------------------------------------
    G, Angle, Gx, Gy = image_gradient(binary_image)
    theta, theta_deg = estimate_card_angle(G, Angle)
    gradient_estimate = ((theta_deg + 90) % 180) - 90

    card_mask = largest_component_mask(binary_image)
    if card_mask is None:
        print('\nNo card-like region was found in this image.')
        return

    rotation_angle = estimate_angle_min_area(card_mask)

    rotated_gray = rotate_with_pil(gray, rotation_angle)
    rotated_mask = rotate_with_pil(card_mask * 255, rotation_angle, nearest=True) > 127

    # A playing card is taller than it is wide. The search squares the card up
    # but cannot tell which of the two 90-degree options it landed on, so add
    # the missing quarter turn when the result is lying on its side.
    rows, cols = np.nonzero(rotated_mask)
    if (cols.max() - cols.min()) > (rows.max() - rows.min()):
        rotation_angle += 90.0
        rotated_gray = rotate_with_pil(gray, rotation_angle)
        rotated_mask = rotate_with_pil(card_mask * 255, rotation_angle, nearest=True) > 127
        rows, cols = np.nonzero(rotated_mask)

    cropped_image = rotated_gray[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    print(f'\nGradient-histogram estimate : {gradient_estimate:.2f} degrees')
    print(f'Minimum-area angle applied  : {rotation_angle:.2f} degrees')

    # ------------------------------------------------------------------
    # 4. Isolate the rank and the suit in the index corner
    # ------------------------------------------------------------------
    binary_card = binary_threshold(cropped_image, threshold_I)
    connectivity = 8

    start = time.perf_counter()
    rank_crop, suit_crop, info = isolate_rank_suit(cropped_image, binary_card, connectivity)
    elapsed = time.perf_counter() - start

    # ------------------------------------------------------------------
    # 5. Name the rank and the suit by template matching on those crops
    #
    #    Only the small isolated glyphs are matched, never the whole card,
    #    which is what the project specification requires.
    # ------------------------------------------------------------------
    rank_bank, suit_bank = build_templates()
    rank_label, rank_score = classify_glyph(rank_crop, rank_bank)
    suit_label, suit_score = classify_glyph(suit_crop, suit_bank)

    print('\n--- Rank/Suit isolation summary ---')
    print(f"Corner used                  : {info['used_corner']}")
    print(f"Connectivity requested       : {connectivity}-connectivity -> "
          f"{info['raw_num_components']} raw components")
    print(f"Alternate connectivity check : {info['alt_connectivity']}-connectivity -> "
          f"{info['alt_num_components']} raw components")
    print(f"Glyph candidates kept        : {info['num_valid']}")
    print(f"Rank glyph(s) merged         : {info['num_rank_glyphs']}")
    print(f"Elapsed time (labeling+pick) : {elapsed:.4f} seconds")

    print('\n========================================')
    if rank_label is None or suit_label is None:
        print('  COULD NOT READ THE CARD')
        print('  The index corner did not yield both a rank and a suit.')
    else:
        print(f'  DETECTED CARD: {rank_label} of {suit_label}')
        print(f'  rank match {rank_score:.2f}   suit match {suit_score:.2f}')
        if min(rank_score, suit_score) < WEAK_MATCH:
            print('  WARNING: weak match, treat this reading as unreliable.')
    print('========================================\n')

    # ------------------------------------------------------------------
    # 6. Figures
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(gray, cmap='gray');         axes[0, 0].set_title('Grayscale')
    axes[0, 1].imshow(I_smooth, cmap='gray');     axes[0, 1].set_title('Smoothed (3x3)')
    axes[0, 2].imshow(binary_image, cmap='gray')
    axes[0, 2].set_title(f'Binary (threshold {threshold_I:.0f})')
    axes[1, 0].imshow(card_mask, cmap='gray');    axes[1, 0].set_title('Largest component: the card')
    axes[1, 1].imshow(cropped_image, cmap='gray')
    axes[1, 1].set_title(f'Straightened and cropped ({rotation_angle:.1f} deg)')
    axes[1, 2].imshow(label_to_rgb(info['labels']))
    axes[1, 2].set_title(f"Labeled components, {info['used_corner']}")
    for axis in axes.ravel():
        axis.axis('off')
    fig.tight_layout()

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.5))
    if rank_crop is not None:
        axes[0].imshow(rank_crop, cmap='gray')
    axes[0].set_title(f'Rank: {rank_label}  ({rank_score:.2f})')
    if suit_crop is not None:
        axes[1].imshow(suit_crop, cmap='gray')
    axes[1].set_title(f'Suit: {suit_label}  ({suit_score:.2f})')
    for axis in axes:
        axis.axis('off')
    if rank_label is not None and suit_label is not None:
        fig.suptitle(f'{rank_label} of {suit_label}', fontsize=15)
    fig.tight_layout()

    plt.show()


if __name__ == '__main__':
    main()
