from collections import Counter
import numpy as np
from pycocotools import mask as mu

CATS = [11, 12, 13, 14, 15, 16, 17, 19]
NAMES = (
    [f"original_category_{c}" for c in CATS]
    + [f"group_max_score_{c}" for c in CATS]
    + [f"group_category_present_{c}" for c in CATS]
    + [
        "raw_score",
        "group_top1",
        "group_top2",
        "margin",
        "mask_area_fraction",
        "bbox_width_fraction",
        "bbox_height_fraction",
        "log_aspect",
        "iou_with_group_topscore_mask",
        "log_group_size",
        "log_same_class_count",
        "semantic_obstacle_overlap",
        "current_residual_ratio",
    ]
)


def encode(m):
    return mu.encode(np.asfortranarray(m.astype(np.uint8)))


def iou(a, b):
    return (
        np.asarray(mu.iou(a, b, [0] * len(b)))
        if a and b
        else np.zeros((len(a), len(b)))
    )


def extract(candidates, semantic):
    cs = sorted(
        [c for c in candidates if c["score"] >= 0.5],
        key=lambda c: (-c["score"], c["category_id"], c["native_candidate_index"]),
    )
    n = len(cs)
    rles = [c["segmentation"] for c in cs]
    pair = iou(rles, rles)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in np.argwhere(np.triu(pair > 0.5, 1)):
        a, b = find(int(i)), find(int(j))
        if a != b:
            parent[max(a, b)] = min(a, b)
    keys = sorted({find(i) for i in range(n)})
    groups = [[i for i in range(n) if find(i) == k] for k in keys]
    masks = [mu.decode(r).astype(bool) for r in rles]
    occupied = np.zeros(semantic.shape, bool)
    residual = []
    for mask in masks:
        area = int(mask.sum())
        residual.append(float((mask & ~occupied).sum() / area) if area else 0.0)
        occupied |= mask
    X = np.zeros((n, len(NAMES)), np.float32)
    h, w = semantic.shape
    for g, ids in enumerate(groups):
        scores = [cs[i]["score"] for i in ids]
        top = ids[0]
        mx = np.array(
            [
                max(
                    [cs[i]["score"] for i in ids if cs[i]["category_id"] == cat],
                    default=0,
                )
                for cat in CATS
            ]
        )
        present = mx > 0
        counts = Counter(cs[i]["category_id"] for i in ids)
        t1 = max(scores)
        t2 = sorted(scores, reverse=True)[1] if len(ids) > 1 else 0.0
        for i in ids:
            c = cs[i]
            mask = masks[i]
            area = int(mask.sum())
            bbox = mu.toBbox(rles[i])
            onehot = np.array([cat == c["category_id"] for cat in CATS], float)
            X[i] = np.concatenate(
                [
                    onehot,
                    mx,
                    present,
                    [
                        c["score"],
                        t1,
                        t2,
                        t1 - t2,
                        area / (h * w),
                        bbox[2] / w,
                        bbox[3] / h,
                        np.log((bbox[2] + 1) / (bbox[3] + 1)),
                        pair[i, top],
                        np.log1p(len(ids)),
                        np.log1p(counts[c["category_id"]]),
                        float((mask & (semantic == 0)).sum() / area) if area else 0.0,
                        residual[i],
                    ],
                ]
            )
    assert np.isfinite(X).all()
    return cs, X, groups
