"""Shared LaRS three-class semantic evaluation helpers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


CLASS_NAMES = ("obstacle", "water", "sky")


def update_confusion(confusion: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> None:
    valid = gt != 255
    bins = np.bincount(
        (gt[valid].astype(np.int64) * 3 + pred[valid]).ravel(), minlength=9
    )
    confusion += bins.reshape(3, 3)


def boundary_counts(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, ...]:
    pred_match = np.zeros(3, dtype=np.int64)
    pred_total = np.zeros(3, dtype=np.int64)
    gt_match = np.zeros(3, dtype=np.int64)
    gt_total = np.zeros(3, dtype=np.int64)
    valid = gt != 255
    structure = np.ones((3, 3), dtype=bool)
    for class_id in range(3):
        gt_mask = (gt == class_id) & valid
        pred_mask = (pred == class_id) & valid
        gt_boundary = gt_mask ^ binary_erosion(
            gt_mask, structure=structure, border_value=0
        )
        pred_boundary = pred_mask ^ binary_erosion(
            pred_mask, structure=structure, border_value=0
        )
        gt_dilated = binary_dilation(gt_boundary, structure=structure, iterations=2)
        pred_dilated = binary_dilation(pred_boundary, structure=structure, iterations=2)
        pred_match[class_id] = np.count_nonzero(pred_boundary & gt_dilated)
        pred_total[class_id] = np.count_nonzero(pred_boundary)
        gt_match[class_id] = np.count_nonzero(gt_boundary & pred_dilated)
        gt_total[class_id] = np.count_nonzero(gt_boundary)
    return pred_match, pred_total, gt_match, gt_total


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def metrics_from_counts(
    confusion: np.ndarray,
    boundary_pred_match: np.ndarray,
    boundary_pred_total: np.ndarray,
    boundary_gt_match: np.ndarray,
    boundary_gt_total: np.ndarray,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    per_class: list[dict[str, object]] = []
    for idx, name in enumerate(CLASS_NAMES):
        tp = float(confusion[idx, idx])
        fp = float(confusion[:, idx].sum() - tp)
        fn = float(confusion[idx, :].sum() - tp)
        bp = _ratio(boundary_pred_match[idx], boundary_pred_total[idx])
        br = _ratio(boundary_gt_match[idx], boundary_gt_total[idx])
        bf = _ratio(2 * bp * br, bp + br) if bp is not None and br is not None else None
        per_class.append(
            {
                "class_id": idx,
                "class_name": name,
                "support_pixels": int(confusion[idx, :].sum()),
                "IoU": _ratio(tp, tp + fp + fn),
                "Dice_F1": _ratio(2 * tp, 2 * tp + fp + fn),
                "Precision": _ratio(tp, tp + fp),
                "Recall": _ratio(tp, tp + fn),
                "BoundaryF": bf,
            }
        )

    def macro(field: str) -> float | None:
        values = [float(row[field]) for row in per_class if row[field] is not None]
        return float(np.mean(values)) if values else None

    overall = {
        "mIoU": macro("IoU"),
        "Dice_F1": macro("Dice_F1"),
        "Precision": macro("Precision"),
        "Recall": macro("Recall"),
        "BoundaryF": macro("BoundaryF"),
        "pixel_accuracy": _ratio(float(np.trace(confusion)), float(confusion.sum())),
        "confusion_matrix_rows_gt_cols_pred": confusion.tolist(),
    }
    return overall, per_class


PALETTE = np.array([[247, 195, 37], [41, 167, 224], [90, 75, 164]], dtype=np.uint8)


def decode_rgb(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB semantic PNG")
    result = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    for i, color in enumerate(PALETTE):
        result[np.all(rgb == color, axis=2)] = i
    if (result == 255).any():
        raise ValueError("Unexpected semantic palette")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["lars-root", "predictions", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    val = a.lars_root / "lars_v1.0.0_annotations/val"
    names = {
        Path(x["file_name"]).stem + ".png"
        for x in json.loads((val / "panoptic_annotations.json").read_text())["images"]
    }
    if len(names) != 198 or {p.name for p in a.predictions.glob("*.png")} != names:
        raise ValueError("Expected all 198 official LaRS Val stems")
    confusion = np.zeros((3, 3), dtype=np.int64)
    counts = np.zeros((4, 3), dtype=np.int64)
    for name in sorted(names):
        gt = np.asarray(Image.open(val / "semantic_masks" / name))
        pred = decode_rgb(np.asarray(Image.open(a.predictions / name)))
        if gt.shape != pred.shape or not np.isin(gt, [0, 1, 2, 255]).all():
            raise ValueError(f"Invalid dimensions or GT classes: {name}")
        update_confusion(confusion, gt, pred)
        counts += np.stack(boundary_counts(gt, pred))
    overall, rows = metrics_from_counts(confusion, *counts)
    metrics = {k: overall[k] * 100 for k in ["mIoU", "BoundaryF"]}
    metrics.update(
        {row["class_name"].capitalize() + "IoU": row["IoU"] * 100 for row in rows}
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(
            dict(
                images=len(names),
                unit="percent",
                metrics=metrics,
                confusion=confusion.tolist(),
            ),
            f,
            indent=2,
        )
    print(metrics)


if __name__ == "__main__":
    main()
