"""Build the Train-only difficulty scores used by AIRS hard sampling."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def raw_features(image_path: Path, mask_path: Path) -> dict[str, float]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise FileNotFoundError(f"Missing image or semantic mask: {image_path}, {mask_path}")
    target_w = 384
    scale = target_w / image.shape[1]
    target_h = max(1, int(round(image.shape[0] * scale)))
    image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    saturation = hsv[..., 1] / 255.0
    value = hsv[..., 2] / 255.0
    water = mask == 1
    obstacle = mask == 0
    valid_water = max(1, int(water.sum()))
    highlight = water & (value >= 0.90) & (saturation <= 0.35)
    overexposed = water & (value >= 0.97)
    vertical_gradient = np.abs(cv2.Sobel(value, cv2.CV_32F, 0, 1, ksize=3))
    reflection_strength = float(vertical_gradient[water].mean()) if water.any() else 0.0
    component_count, _ = cv2.connectedComponents(obstacle.astype(np.uint8), connectivity=8)
    contours, _ = cv2.findContours(
        obstacle.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    perimeter = sum(cv2.arcLength(contour, closed=True) for contour in contours)
    area = max(1.0, float(obstacle.sum()))
    return {
        "highlight_ratio": float(highlight.sum() / valid_water),
        "overexposure_ratio": float(overexposed.sum() / valid_water),
        "reflection_strength": reflection_strength,
        "fragment_count": float(max(0, component_count - 1)),
        "boundary_complexity": float(perimeter / np.sqrt(area)),
        "obstacle_area_ratio": float(obstacle.mean()),
    }


def robust_normalize(values: np.ndarray) -> np.ndarray:
    low, high = np.percentile(values, [5, 95])
    return np.clip((values - low) / max(1.0e-12, high - low), 0.0, 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--semantic-masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.train_json.read_text(encoding="utf-8"))
    rows = []
    for index, item in enumerate(data["images"], 1):
        features = raw_features(
            args.images / item["file_name"],
            args.semantic_masks / f"{Path(item['file_name']).stem}.png",
        )
        rows.append({"image_id": int(item["id"]), "file_name": item["file_name"], **features})
        if index % 250 == 0 or index == len(data["images"]):
            print(f"[difficulty {index}/{len(data['images'])}]", flush=True)
    if not rows:
        raise ValueError("The training JSON contains no images")

    feature_names = (
        "highlight_ratio",
        "overexposure_ratio",
        "reflection_strength",
        "fragment_count",
        "boundary_complexity",
    )
    normalized = {
        name: robust_normalize(np.asarray([row[name] for row in rows], dtype=np.float64))
        for name in feature_names
    }
    for index, row in enumerate(rows):
        row["difficulty_score"] = float(
            0.25 * normalized["highlight_ratio"][index]
            + 0.10 * normalized["overexposure_ratio"][index]
            + 0.25 * normalized["reflection_strength"][index]
            + 0.20 * normalized["fragment_count"][index]
            + 0.20 * normalized["boundary_complexity"][index]
        )
    scores = np.asarray([row["difficulty_score"] for row in rows])
    easy_cut, hard_cut = np.quantile(scores, [0.30, 0.70])
    for row in rows:
        row["difficulty_label"] = (
            "easy" if row["difficulty_score"] <= easy_cut
            else "hard" if row["difficulty_score"] >= hard_cut
            else "medium"
        )
        row["split_usage"] = "train_sampling_only"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output} with {len(rows)} Train images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
