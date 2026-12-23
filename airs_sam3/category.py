from collections import Counter
import numpy as np
import torch
from torch import nn
from pycocotools import mask as mu

CATS = [11, 12, 13, 14, 15, 16, 17, 19]


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_norm = nn.LayerNorm(256, elementwise_affine=False)
        self.net = nn.Sequential(
            nn.LayerNorm(293),
            nn.Linear(293, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 9),
        )

    def forward(self, z, x):
        return self.net(torch.cat([self.visual_norm(z), x], 1))


def labels(cs, ids, segments):
    valid = [
        s for s in segments if s["category_id"] in CATS and not s.get("iscrowd", 0)
    ]
    rles = [encode(ids == s["id"]) for s in valid]
    mat = iou([c["segmentation"] for c in cs], rles)
    n = len(cs)
    max_iou = mat.max(1) if len(valid) else np.zeros(n)
    matched = mat.argmax(1) if len(valid) else np.full(n, -1)
    y = np.full(n, -1, np.int64)
    y[max_iou < 0.3] = 8
    for k in np.flatnonzero(max_iou > 0.5):
        y[k] = CATS.index(valid[matched[k]]["category_id"])
    crowd = [s["id"] for s in segments if s.get("iscrowd", 0)]
    ignore = (~np.isin(ids, [s["id"] for s in segments])) | np.isin(ids, crowd)
    from pycocotools import mask as mu

    ignored = 0
    for k, c in enumerate(cs):
        mask = mu.decode(c["segmentation"]).astype(bool)
        area = mask.sum()
        if area == 0 or (mask & ignore).sum() / max(area, 1) > 0.5:
            y[k] = -1
            ignored += 1
    raw = np.bincount(y[y >= 0], minlength=9)
    capped = 0
    for j in range(len(valid)):
        positive = [k for k in range(n) if matched[k] == j and 0 <= y[k] < 8]
        ordered = sorted(
            positive,
            key=lambda k: (
                -max_iou[k],
                -cs[k]["score"],
                cs[k]["category_id"],
                cs[k]["native_candidate_index"],
            ),
        )
        for k in ordered[3:]:
            y[k] = -1
            capped += 1
    return y, {
        "GT_counts": dict(Counter(s["category_id"] for s in valid)),
        "raw_target_counts": raw.tolist(),
        "retained_target_counts": np.bincount(y[y >= 0], minlength=9).tolist(),
        "ignored_crowd_void_or_empty": ignored,
        "positive_duplicates_capped": capped,
        "ignored_total": int((y < 0).sum()),
    }


def metrics(y, p):
    cm = np.zeros((9, 9), np.int64)
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm)
    pred = cm.sum(0)
    true = cm.sum(1)
    precision = np.divide(tp, pred, out=np.zeros(9, float), where=pred > 0)
    recall = np.divide(tp, true, out=np.zeros(9, float), where=true > 0)
    f1 = np.divide(2 * tp, pred + true, out=np.zeros(9, float), where=(pred + true) > 0)
    return {
        "macro_F1": float(f1.mean()),
        "per_class_F1": f1.tolist(),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "confusion": cm.tolist(),
        "background_precision": float(precision[8]),
        "background_recall": float(recall[8]),
        "accuracy": float(tp.sum() / max(len(y), 1)),
    }


def choose(cs, groups, p):
    winners = []
    records = []
    labels = p.argmax(1)
    for g, ids in enumerate(groups):
        alive = [i for i in ids if labels[i] != 8]
        if not alive:
            records.append({"group": g, "winner": None, "decision": "all_background"})
            continue
        i = min(
            alive,
            key=lambda j: (
                -float(p[j, :8].max()),
                -cs[j]["score"],
                cs[j]["category_id"],
                cs[j]["native_candidate_index"],
            ),
        )
        c = dict(cs[i])
        c["original_category_id"] = c["category_id"]
        c["category_id"] = CATS[labels[i]]
        c["rank_score"] = float(p[i, :8].max())
        winners.append(c)
        records.append(
            {
                "group": g,
                "winner": c["candidate_identity"],
                "category": c["category_id"],
                "rank_score": c["rank_score"],
                "original_score": c["score"],
            }
        )
    return winners, records


def visual_fuse(cs, semantic):
    # The category head ranks candidates after SAM3 confidence filtering.
    assert all(c["score"] >= 0.5 and c["passed_confidence"] for c in cs)
    selected = sorted(
        cs,
        key=lambda c: (-c["rank_score"], c["category_id"], c["native_candidate_index"]),
    )
    rles = [c["segmentation"] for c in selected]
    pair = np.asarray(mu.iou(rles, rles, [0] * len(rles))) if rles else None
    kept = []
    suppressed = {}
    for i in range(len(selected)):
        targets = [j for j in kept if pair[i, j] > 0.5]
        if targets:
            suppressed[i] = targets[0]
        else:
            kept.append(i)
    cls = np.array([1, 3, 5], np.uint8)[semantic]
    inst = np.zeros(semantic.shape, np.uint16)
    records = []
    n = 0
    for i, c in enumerate(selected):
        d = {
            k: c[k]
            for k in [
                "candidate_identity",
                "category_id",
                "score",
                "rank_score",
                "native_candidate_index",
            ]
        }
        d.update(
            instance_id=None,
            original_area=int(mu.area(c["segmentation"])),
            remaining_area=None,
            retained_ratio=None,
            suppressed_by=None,
        )
        if i in suppressed:
            d.update(
                decision="duplicate_suppressed",
                suppressed_by=selected[suppressed[i]]["candidate_identity"],
            )
        else:
            mask = mu.decode(c["segmentation"]).astype(bool)
            assert mask.shape == semantic.shape
            rem = mask & (inst == 0)
            area = int(rem.sum())
            ratio = area / d["original_area"] if d["original_area"] else 0
            d.update(remaining_area=area, retained_ratio=ratio)
            if not area:
                d["decision"] = "empty_or_fully_occluded"
            elif ratio < 0.25:
                d["decision"] = "residual_rejected"
            else:
                n += 1
                assert n <= 65535
                cls[rem] = c["category_id"]
                inst[rem] = n
                d.update(instance_id=n, decision="assigned")
        records.append(d)
    return np.stack(
        [cls, (inst // 256).astype(np.uint8), (inst % 256).astype(np.uint8)], -1
    ), records


from .candidate_features import encode, iou
