"""Convert LaRS panoptic annotations to SAM3/COCO instance JSON.

The converter keeps only LaRS ``isthing=1`` categories and writes compressed
COCO RLE masks from the original pixels. DecodeRle decodes these masks lazily.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


Image.MAX_IMAGE_PIXELS = None


def default_workspace_root() -> Path:
    return Path(__file__).resolve().parents[1]


def panoptic_rgb_to_id(mask: np.ndarray) -> np.ndarray:
    """Decode official GT segment IDs, not prediction-side instance IDs."""
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError("Panoptic IDs must have an integer dtype")
    if mask.ndim == 2:
        return mask.astype(np.int64)
    if mask.ndim != 3 or mask.shape[2] != 3 or np.any(mask < 0) or np.any(mask > 255):
        raise ValueError("Expected an RGB panoptic PNG or a 2-D integer ID map")
    mask = mask.astype(np.int64)
    return mask[..., 0] + 256 * mask[..., 1] + 256 * 256 * mask[..., 2]


def binary_mask_to_coco_rle(mask: np.ndarray) -> Dict:
    """Encode a binary H x W mask as compressed COCO RLE (ASCII counts)."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a 2-D binary mask")
    mask = np.asfortranarray(np.asarray(mask, dtype=np.uint8))
    rle = mask_utils.encode(mask)
    counts = rle["counts"]
    if isinstance(counts, bytes):
        rle["counts"] = counts.decode("ascii")
    return rle


def binary_mask_to_uncompressed_rle(mask: np.ndarray) -> Dict:
    """Compatibility alias; despite its historical name, returns compressed RLE."""
    return binary_mask_to_coco_rle(mask)


def split_images(images: Iterable[Dict], val_fraction: float, seed: int) -> Tuple[set, set]:
    ids = [int(image["id"]) for image in images]
    rng = random.Random(seed)
    rng.shuffle(ids)
    val_count = max(1, int(round(len(ids) * val_fraction))) if ids else 0
    val_ids = set(ids[:val_count])
    train_ids = set(ids[val_count:])
    return train_ids, val_ids


def thing_categories_from_panoptic(panoptic_json: Dict) -> List[Dict]:
    return [
        category
        for category in panoptic_json["categories"]
        if int(category.get("isthing", 0)) == 1
    ]


def convert_split(
    panoptic_json: Dict,
    panoptic_dir: Path,
    image_ids: set,
    min_area: int,
) -> Dict:
    if min_area < 1:
        raise ValueError("min_area must be at least 1")
    images_by_id = {int(image["id"]): image for image in panoptic_json["images"]}
    if len(images_by_id) != len(panoptic_json["images"]):
        raise ValueError("Duplicate image IDs in panoptic JSON")
    if not image_ids <= images_by_id.keys():
        raise ValueError("Selected image IDs are missing from panoptic JSON")
    panoptic_image_ids = [int(a["image_id"]) for a in panoptic_json["annotations"]]
    if len(panoptic_image_ids) != len(set(panoptic_image_ids)):
        raise ValueError("Duplicate panoptic annotations for an image")
    if not set(panoptic_image_ids) <= images_by_id.keys():
        raise ValueError("Panoptic annotation references an unknown image")
    if not image_ids <= set(panoptic_image_ids):
        raise ValueError("Missing panoptic annotation for a selected image")
    category_ids = [int(c["id"]) for c in panoptic_json["categories"]]
    if len(category_ids) != len(set(category_ids)):
        raise ValueError("Duplicate category IDs")
    thing_categories = thing_categories_from_panoptic(panoptic_json)
    thing_ids = {int(category["id"]) for category in thing_categories}

    output_images = [images_by_id[image_id] for image_id in image_ids if image_id in images_by_id]
    output_images.sort(key=lambda item: int(item["id"]))
    annotations = []
    next_ann_id = 1

    for panoptic_ann in panoptic_json["annotations"]:
        image_id = int(panoptic_ann["image_id"])
        if image_id not in image_ids:
            continue
        mask_name = panoptic_ann.get("file_name")
        if mask_name is None:
            image_name = images_by_id[image_id]["file_name"]
            mask_name = str(Path(image_name).with_suffix(".png"))
        mask_path = panoptic_dir / mask_name
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing panoptic PNG: {mask_path}")
        with Image.open(mask_path) as image:
            panoptic_ids = panoptic_rgb_to_id(np.array(image))
        image_info = images_by_id[image_id]
        if panoptic_ids.shape != (int(image_info["height"]), int(image_info["width"])):
            raise ValueError(f"Panoptic PNG size mismatch for image {image_id}: {mask_path}")
        segments = panoptic_ann.get("segments_info", [])
        segment_ids = [int(s["id"]) for s in segments]
        if len(segment_ids) != len(set(segment_ids)) or 0 in segment_ids:
            raise ValueError(f"Duplicate or void segment ID in image {image_id}")
        observed = set(np.unique(panoptic_ids).tolist()) - {0}
        if observed != set(segment_ids):
            raise ValueError(f"PNG/JSON segment IDs differ for image {image_id}: "
                             f"missing={set(segment_ids) - observed}, extra={observed - set(segment_ids)}")

        for segment in segments:
            category_id = int(segment["category_id"])
            if category_id not in category_ids:
                raise ValueError(f"Unknown category {category_id} in image {image_id}")
            if category_id not in thing_ids:
                continue
            segment_id = int(segment["id"])
            binary_mask = panoptic_ids == segment_id
            area = int(binary_mask.sum())
            rle = binary_mask_to_coco_rle(binary_mask)
            bbox = [float(v) for v in mask_utils.toBbox(rle)]
            if area != segment["area"] or bbox != list(segment["bbox"]):
                raise ValueError(f"Pixel area/bbox disagrees with JSON: image {image_id}, segment {segment_id}")
            if area < min_area:
                continue
            annotations.append(
                {
                    "id": next_ann_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": int(segment.get("iscrowd", 0)),
                    **({"ignore": segment["ignore"]} if "ignore" in segment else {}),
                    "segmentation": rle,
                }
            )
            next_ann_id += 1

    return {
        "info": panoptic_json.get("info", {}),
        "licenses": panoptic_json.get("licenses", []),
        "images": output_images,
        "annotations": annotations,
        "categories": thing_categories,
    }

def filter_images_without_annotations(data: Dict, split_name: str) -> Dict:
    """Remove images that have no valid thing-instance annotations.

    SAM3 training requires at least one find query per datapoint. If an image has
    no valid thing annotation after LaRS panoptic filtering, the dataset loader
    will repeatedly raise "No find queries". We filter only the training JSON
    before training starts.
    """
    annotated_image_ids = {
        int(annotation["image_id"])
        for annotation in data.get("annotations", [])
    }

    original_images = data.get("images", [])
    kept_images = [
        image
        for image in original_images
        if int(image["id"]) in annotated_image_ids
    ]
    kept_image_ids = {int(image["id"]) for image in kept_images}

    kept_annotations = [
        annotation
        for annotation in data.get("annotations", [])
        if int(annotation["image_id"]) in kept_image_ids
    ]

    removed = len(original_images) - len(kept_images)
    if removed > 0:
        print(
            f"Filtered {removed} {split_name} images without valid thing "
            f"annotations / find queries"
        )

    return {
        **data,
        "images": kept_images,
        "annotations": kept_annotations,
    }

def limit_panoptic_json(panoptic_json: Dict, limit_images: int, seed: int) -> Dict:
    if not limit_images:
        return panoptic_json
    rng = random.Random(seed)
    image_ids = [int(image["id"]) for image in panoptic_json["images"]]
    rng.shuffle(image_ids)
    selected_ids = set(image_ids[:limit_images])
    return {
        **panoptic_json,
        "images": [
            image
            for image in panoptic_json["images"]
            if int(image["id"]) in selected_ids
        ],
        "annotations": [
            annotation
            for annotation in panoptic_json["annotations"]
            if int(annotation["image_id"]) in selected_ids
        ],
    }


def convert_query_only_split(
    image_annotations: Dict,
    images_dir: Path,
    categories: List[Dict],
    limit_images: int,
    seed: int,
) -> Dict:
    records = list(image_annotations.get("annotations", []))
    if limit_images:
        rng = random.Random(seed)
        rng.shuffle(records)
        records = records[:limit_images]

    output_images = []
    for index, record in enumerate(records, start=1):
        file_name = record["file_name"]
        image_path = images_dir / file_name
        if not image_path.exists():
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        output_images.append(
            {
                "id": int(record.get("id", index)),
                "width": width,
                "height": height,
                "file_name": file_name,
                "labels": record.get("labels", {}),
            }
        )

    output_images.sort(key=lambda item: int(item["id"]))
    return {
        "info": {
            **image_annotations.get("info", {}),
            "has_gt": False,
            "prediction_only": True,
            "note": (
                "LaRS Test has no local instance GT. Quantitative metrics are "
                "disabled; use this split only for prediction export."
            ),
        },
        "licenses": image_annotations.get("licenses", []),
        "images": output_images,
        "annotations": [],
        "categories": categories,
    }


def main() -> None:
    workspace = default_workspace_root()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lars-root",
        type=Path,
        default=workspace / "Public_datasets" / "LaRS",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "outputs" / "airs_data" / "lars",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-area", type=int, default=1,
                        help="Minimum instance area; keep 1 for lossless official Val GT.")
    parser.add_argument(
        "--limit-images",
        type=int,
        default=0,
        help="Optional deterministic image limit for smoke datasets.",
    )
    parser.add_argument(
        "--skip-train-val",
        action="store_true",
        help="Skip train/val panoptic conversion; useful when only writing test queries.",
    )
    parser.add_argument(
        "--write-test",
        action="store_true",
        help="Write a query-only JSON for the official LaRS test split.",
    )
    parser.add_argument(
        "--test-output",
        type=Path,
        default=None,
        help="Optional output path for the query-only LaRS test JSON.",
    )
    parser.add_argument(
        "--limit-test-images",
        type=int,
        default=0,
        help="Optional deterministic image limit for LaRS test query JSON.",
    )
    parser.add_argument(
        "--use-official-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the official LaRS val panoptic annotations for val.json.",
    )
    args = parser.parse_args()
    if args.min_area < 1 or args.limit_images < 0:
        parser.error("--min-area must be >= 1 and --limit-images must be >= 0")
    if not args.skip_train_val and (not args.use_official_val or args.limit_images or args.min_area != 1):
        print("WARNING: these options do not produce complete official Val instance GT. "
              "Use --use-official-val --min-area 1 --limit-images 0 for evaluation.")

    train_ann_root = args.lars_root / "lars_v1.0.0_annotations" / "train"
    train_panoptic_path = train_ann_root / "panoptic_annotations.json"
    train_panoptic_dir = train_ann_root / "panoptic_masks"
    with train_panoptic_path.open("r", encoding="utf-8") as handle:
        train_panoptic_json = json.load(handle)

    categories = thing_categories_from_panoptic(train_panoptic_json)
    train_panoptic_json = limit_panoptic_json(
        train_panoptic_json,
        limit_images=args.limit_images,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_train_val:
        train_ids = {int(image["id"]) for image in train_panoptic_json["images"]}
        train_data = convert_split(
            train_panoptic_json,
            train_panoptic_dir,
            train_ids,
            args.min_area,
        )
        train_data = filter_images_without_annotations(train_data, split_name="train")
        if args.use_official_val:
            val_ann_root = args.lars_root / "lars_v1.0.0_annotations" / "val"
            val_panoptic_path = val_ann_root / "panoptic_annotations.json"
            val_panoptic_dir = val_ann_root / "panoptic_masks"
            with val_panoptic_path.open("r", encoding="utf-8") as handle:
                val_panoptic_json = json.load(handle)
            val_panoptic_json = limit_panoptic_json(
                val_panoptic_json,
                limit_images=args.limit_images,
                seed=args.seed,
            )
            val_ids = {int(image["id"]) for image in val_panoptic_json["images"]}
            val_data = convert_split(
                val_panoptic_json,
                val_panoptic_dir,
                val_ids,
                args.min_area,
            )
        else:
            train_ids, val_ids = split_images(
                train_panoptic_json["images"],
                val_fraction=args.val_fraction,
                seed=args.seed,
            )
            train_data = convert_split(
                train_panoptic_json,
                train_panoptic_dir,
                train_ids,
                args.min_area,
            )
            val_data = convert_split(
                train_panoptic_json,
                train_panoptic_dir,
                val_ids,
                args.min_area,
            )
        outputs = {"train": train_data, "val": val_data}
        for split, data in outputs.items():
            out_path = args.output_dir / f"{split}.json"
            with out_path.open("w", encoding="utf-8") as handle:
                json.dump(data, handle)
            print(
                f"Wrote {out_path} with {len(data['images'])} images and "
                f"{len(data['annotations'])} annotations"
            )

    if args.write_test:
        test_annotations_path = (
            args.lars_root
            / "lars_v1.0.0_annotations"
            / "test"
            / "image_annotations.json"
        )
        with test_annotations_path.open("r", encoding="utf-8") as handle:
            test_annotations = json.load(handle)
        test_data = convert_query_only_split(
            image_annotations=test_annotations,
            images_dir=args.lars_root / "lars_v1.0.0_images" / "test" / "images",
            categories=categories,
            limit_images=args.limit_test_images,
            seed=args.seed,
        )
        out_path = args.test_output or args.output_dir / "test_prediction_only.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(test_data, handle)
        print(
            f"Wrote {out_path} with {len(test_data['images'])} images and "
            f"{len(test_data['annotations'])} annotations"
        )


if __name__ == "__main__":
    main()
