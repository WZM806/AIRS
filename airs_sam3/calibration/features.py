"""Static component descriptors used by the frozen Train-only calibration."""

import cv2
import numpy as np

NAMES = [
    "margin_mean",
    "margin_min",
    "margin_max",
    "margin_p10",
    "margin_p25",
    "margin_p50",
    "margin_p75",
    "obstacle_mean",
    "obstacle_min",
    "obstacle_max",
    "water_mean",
    "water_min",
    "water_max",
    "entropy_mean",
    "log_area",
    "log_width",
    "log_height",
    "log_perimeter",
    "compactness",
    "centroid_x",
    "centroid_y",
]


def features(pan, raw):
    """raw is 3 x N_static, before the historical obstacle evidence floor."""
    mask = pan[:, :, 0] == 1
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    ids = labels[mask]
    assert raw.shape == (3, len(ids))
    area = stats[:, cv2.CC_STAT_AREA]
    m = raw[0] - raw[1]
    sums = raw.sum(0)
    p = np.divide(raw, sums[None], out=np.full_like(raw, 1 / 3), where=sums[None] > 0)
    ent = -(p * np.log(np.maximum(p, 1e-12))).sum(0)
    f = np.zeros((n, len(NAMES)), np.float64)

    def aggregate(v, cols):
        f[:, cols[0]] = np.bincount(ids, weights=v, minlength=n) / np.maximum(area, 1)
        low = np.full(n, np.inf)
        high = np.full(n, -np.inf)
        np.minimum.at(low, ids, v)
        np.maximum.at(high, ids, v)
        f[:, cols[1]] = low
        f[:, cols[2]] = high

    aggregate(m, [0, 1, 2])
    aggregate(raw[0], [7, 8, 9])
    aggregate(raw[1], [10, 11, 12])
    f[:, 13] = np.bincount(ids, weights=ent, minlength=n) / np.maximum(area, 1)
    order = np.argsort(ids, kind="stable")
    grouped = m[order]
    counts = np.bincount(ids, minlength=n)
    starts = np.cumsum(counts) - counts
    for k in range(1, n):
        f[k, 3:7] = np.quantile(
            grouped[starts[k] : starts[k] + counts[k]], [0.1, 0.25, 0.5, 0.75]
        )
    horizontal = (labels[:, :-1] == labels[:, 1:]) & (labels[:, :-1] > 0)
    vertical = (labels[:-1] == labels[1:]) & (labels[:-1] > 0)
    shared = np.bincount(labels[:, :-1][horizontal], minlength=n) + np.bincount(
        labels[:-1][vertical], minlength=n
    )
    perimeter = 4 * area - 2 * shared
    f[:, 14] = np.log1p(area)
    f[:, 15] = np.log1p(stats[:, cv2.CC_STAT_WIDTH])
    f[:, 16] = np.log1p(stats[:, cv2.CC_STAT_HEIGHT])
    f[:, 17] = np.log1p(np.maximum(perimeter, 0))
    f[:, 18] = 4 * np.pi * area / np.maximum(perimeter, 1) ** 2
    f[:, 19] = centroids[:, 0] / pan.shape[1]
    f[:, 20] = centroids[:, 1] / pan.shape[0]
    f[0] = 0
    assert np.isfinite(f).all()
    return labels, f, area
