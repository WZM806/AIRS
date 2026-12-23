"""Verify COCO instance GT against every original LaRS panoptic pixel (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def unique_records(records, key, label):
    result = {}
    for record in records:
        value = int(record[key])
        if value in result:
            raise ValueError(f"Duplicate {label}: {value}")
        result[value] = record
    return result


def verify(lars_root, converted_json, split="val", expected_images=None, expected_instances=None):
    """Reject omissions, duplicate instances, polygons, and any pixel mismatch."""
    if split not in ("train", "val"):
        raise ValueError("Only official Train/Val have local panoptic GT")
    ann_root = Path(lars_root) / "lars_v1.0.0_annotations" / split
    source_path = ann_root / "panoptic_annotations.json"
    target_path = Path(converted_json)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    target = json.loads(target_path.read_text(encoding="utf-8"))
    images = unique_records(source["images"], "id", "official image ID")
    converted_images = unique_records(target["images"], "id", "converted image ID")
    if set(images) != set(converted_images):
        raise ValueError("Image set differs from the complete official split")
    panoptic = unique_records(source["annotations"], "image_id", "panoptic image ID")
    if set(panoptic) != set(images):
        raise ValueError("Official image and panoptic annotation sets differ")
    categories = unique_records(source["categories"], "id", "official category ID")
    things = {k: v for k, v in categories.items() if int(v.get("isthing", 0)) == 1}
    converted_categories = unique_records(target["categories"], "id", "converted category ID")
    if things != converted_categories:
        raise ValueError("Converted categories must preserve official thing IDs and metadata")
    unique_records(target["annotations"], "id", "converted annotation ID")
    grouped = defaultdict(list)
    for annotation in target["annotations"]:
        if annotation["image_id"] not in images or annotation["category_id"] not in things:
            raise ValueError("Annotation references an unknown image or non-thing category")
        grouped[annotation["image_id"]].append(annotation)

    checked = crowd = ignored = empty_images = void_pixels = 0
    png_digest = hashlib.sha256()
    for image_id, image in images.items():
        for field in ("id", "file_name", "width", "height"):
            if image[field] != converted_images[image_id][field]:
                raise ValueError(f"Image {image_id}: {field} mismatch")
        annotation = panoptic[image_id]
        png = ann_root / "panoptic_masks" / annotation["file_name"]
        if not png.is_file():
            raise FileNotFoundError(f"Missing official panoptic PNG: {png}")
        png_digest.update(annotation["file_name"].encode("utf-8"))
        png_digest.update(hashlib.sha256(png.read_bytes()).digest())
        with Image.open(png) as im:
            rgb = np.asarray(im)
        if rgb.shape != (image["height"], image["width"], 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Image {image_id}: official RGB PNG shape/type mismatch")
        # Independent decoding: GT segment IDs must match JSON, not local query IDs.
        rgb = rgb.astype(np.int64)
        ids = rgb[..., 0] + (rgb[..., 1] << 8) + (rgb[..., 2] << 16)
        segments = unique_records(annotation["segments_info"], "id", "official segment ID")
        observed = set(np.unique(ids).tolist()) - {0}
        if 0 in segments or observed != set(segments):
            raise ValueError(f"Image {image_id}: PNG/JSON segment IDs differ")
        if any(s["category_id"] not in categories for s in segments.values()):
            raise ValueError(f"Image {image_id}: unknown official segment category")
        expected = {k: s for k, s in segments.items() if s["category_id"] in things}
        empty_images += not expected
        void_pixels += int(np.count_nonzero(ids == 0))
        matched = set()
        for converted in grouped[image_id]:
            rle = converted["segmentation"]
            if not isinstance(rle, dict) or rle.get("size") != [image["height"], image["width"]]:
                raise ValueError(f"Image {image_id}: expected original-size COCO RLE, not polygons")
            if isinstance(rle.get("counts"), list):
                rle = mask_utils.frPyObjects(rle, image["height"], image["width"])
            elif not isinstance(rle.get("counts"), str):
                raise ValueError(f"Image {image_id}: invalid COCO RLE counts")
            decoded = mask_utils.decode(rle).astype(bool)
            if decoded.shape != ids.shape or not decoded.any():
                raise ValueError(f"Image {image_id}: empty or incorrectly sized mask")
            covered = np.unique(ids[decoded])
            if len(covered) != 1 or int(covered[0]) not in expected:
                raise ValueError(f"Image {image_id}: mask crosses segments or covers stuff/void")
            segment_id = int(covered[0])
            if segment_id in matched:
                raise ValueError(f"Image {image_id}: duplicate instance for segment {segment_id}")
            original = ids == segment_id
            difference = int(np.count_nonzero(original != decoded))
            intersection = int(np.count_nonzero(original & decoded))
            union = int(np.count_nonzero(original | decoded))
            if difference != 0 or intersection != union:
                raise ValueError(f"Image {image_id}, segment {segment_id}: {difference} differing pixels")
            ys, xs = np.nonzero(original)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
            area = int(original.sum())
            segment = expected[segment_id]
            if converted["category_id"] != segment["category_id"]:
                raise ValueError(f"Image {image_id}, segment {segment_id}: category mismatch")
            if any(item["area"] != area or list(item["bbox"]) != bbox for item in (segment, converted)):
                raise ValueError(f"Image {image_id}, segment {segment_id}: area/bbox mismatch")
            if converted.get("iscrowd", 0) != segment.get("iscrowd", 0):
                raise ValueError(f"Image {image_id}, segment {segment_id}: iscrowd mismatch")
            if converted.get("ignore", 0) != segment.get("ignore", 0):
                raise ValueError(f"Image {image_id}, segment {segment_id}: ignore mismatch")
            matched.add(segment_id)
            crowd += int(segment.get("iscrowd", 0) != 0)
            ignored += int(segment.get("ignore", 0) != 0)
            checked += 1
        if matched != set(expected):
            raise ValueError(f"Image {image_id}: missing thing instances {set(expected) - matched}")
    if expected_images is not None and len(images) != expected_images:
        raise ValueError(f"Expected {expected_images} images, found {len(images)}")
    if expected_instances is not None and checked != expected_instances:
        raise ValueError(f"Expected {expected_instances} instances, found {checked}")
    return {
        "status": "PASS", "split": split, "images": len(images), "instances": checked,
        "crowd_instances": crowd, "noncrowd_instances": checked - crowd,
        "explicitly_ignored_instances": ignored, "images_without_things": empty_images,
        "void_pixels_excluded": void_pixels, "minimum_mask_iou": 1.0 if checked else None,
        "difference_pixels": 0,
        "official_json_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "official_pngs_sha256": png_digest.hexdigest(),
        "converted_json_sha256": hashlib.sha256(target_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lars-root", type=Path, required=True)
    parser.add_argument("--converted-json", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--expected-images", type=int)
    parser.add_argument("--expected-instances", type=int)
    args = parser.parse_args()
    if args.split == "val":
        if args.expected_images is None:
            args.expected_images = 198
        if args.expected_instances is None:
            args.expected_instances = 1107
    print(json.dumps(verify(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
