"""Refit the selected static calibrator configuration on the fixed LaRS Train partition."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="calibration_inputs from Train inference",
    )
    p.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Official LaRS train annotation directory",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.annotations.name.lower() != "train" or a.output.exists():
        raise ValueError("Require official Train annotations and a new output path")
    import cv2
    import numpy as np
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from airs_sam3.calibration.features import NAMES
    from airs_sam3.split import train_split

    official = json.loads((a.annotations / "panoptic_annotations.json").read_text())
    split = train_split(official)
    train = [r["file_name"] for r in split if r["partition"] == "train"]
    calibration = [r["file_name"] for r in split if r["partition"] == "calibration"]
    if (
        len(set(train)) != 2085
        or len(set(calibration)) != 520
        or set(train) & set(calibration)
    ):
        raise ValueError("Invalid fixed Train-only partition")
    if {im["file_name"] for im in official["images"]} != set(train + calibration):
        raise ValueError("Annotations do not match the official Train partition")
    annotations = {Path(r["file_name"]).stem: r for r in official["annotations"]}
    arrays, targets = [], []
    for name in train:
        stem = Path(name).stem
        pan = np.asarray(Image.open(a.inputs / f"{stem}.png"))
        gt = np.asarray(Image.open(a.annotations / "panoptic_masks" / f"{stem}.png"))
        sem = np.asarray(Image.open(a.annotations / "semantic_masks" / f"{stem}.png"))
        if pan.shape != gt.shape or sem.shape != pan.shape[:2]:
            raise ValueError(f"{stem}: incompatible original dimensions")
        n, labels = cv2.connectedComponents(
            (pan[:, :, 0] == 1).astype(np.uint8), connectivity=8
        )
        area = np.bincount(labels.ravel(), minlength=n)
        with np.load(a.inputs / f"{stem}.npz", allow_pickle=False) as cache:
            x = cache["X"]
            if (
                x.shape != (n, 21)
                or not np.isfinite(x).all()
                or not np.array_equal(area, cache["area"])
            ):
                raise ValueError(f"{stem}: inconsistent component cache")
        stat = pan[:, :, 0] == 1
        count = lambda mask: np.bincount(labels[stat & mask], minlength=n)
        static = count(gt[:, :, 0] == 1)
        dynamic = count(np.isin(gt[:, :, 0], [11, 12, 13, 14, 15, 16, 17, 19]))
        water = count(
            cv2.erode(
                (sem == 1).astype(np.uint8), np.ones((21, 21), np.uint8), iterations=1
            ).astype(bool)
        )
        rgb = gt.astype(np.int64)
        ids = rgb[:, :, 0] + 256 * rgb[:, :, 1] + 65536 * rgb[:, :, 2]
        crowd = [
            r["id"] for r in annotations[stem]["segments_info"] if r.get("iscrowd", 0)
        ]
        ignored = count((gt[:, :, 0] == 0) | np.isin(ids, crowd))
        y = np.full(n, -1, np.int8)
        y[static / np.maximum(area, 1) >= 0.5] = 1
        y[(water / np.maximum(area, 1) >= 0.9) & (static == 0) & (dynamic == 0)] = 0
        y[ignored / np.maximum(area, 1) > 0.5] = -1
        y[0] = -1
        arrays.append(x[y >= 0])
        targets.append(y[y >= 0])
    x, y = np.concatenate(arrays), np.concatenate(targets)
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Training requires both component classes")
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(
        C=0.1,
        class_weight="balanced",
        solver="lbfgs",
        tol=1e-6,
        max_iter=1000,
        random_state=20260917,
    ).fit(scaler.transform(x), y)
    if model.n_iter_[0] >= 1000:
        raise RuntimeError("Static calibrator did not converge")
    frozen = dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
        features=NAMES,
        threshold=0.8,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, indent=2)


if __name__ == "__main__":
    main()
