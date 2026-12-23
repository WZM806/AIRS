"""CPU-only regression tests for lossless official LaRS instance GT."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from scripts.prepare_lars_coco import (
    binary_mask_to_coco_rle, binary_mask_to_uncompressed_rle,
    convert_split, main, panoptic_rgb_to_id,
)
from scripts.verify_lars_instance_gt import main as verify_main, verify


class TestOfficialInstanceGT(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mask = np.full((9, 11), 3, dtype=np.int64)
        self.mask[0, 0] = 65547  # one pixel, Boat
        self.mask[1:6, 1:6] = 131086  # ring and disconnected region, Buoy
        self.mask[2:5, 2:5] = 3
        self.mask[7, 1:3] = 131086
        self.mask[1, 8:10] = 196620  # nonrectangular Row boat, crowd
        self.mask[2:5, 9] = 196620
        self.mask[8, 10] = 0  # void is not an instance
        self.source = self.fixture("val", 1)
        self.fixture("train", 101)
        self.output = self.root / "converted.json"

    def fixture(self, split, first_id):
        folder = self.root / "lars_v1.0.0_annotations" / split
        (folder / "panoptic_masks").mkdir(parents=True)
        cats = [{"id": c, "name": str(c), "isthing": int(c != 3)} for c in (3, 11, 12, 14)]
        images, annotations = [], []
        for index, ids in enumerate((self.mask, np.full_like(self.mask, 3))):
            iid = first_id + index
            name = f"{split}_{iid}"
            images.append({"id": iid, "file_name": name + ".jpg", "height": 9, "width": 11})
            rgb = np.stack((ids % 256, (ids // 256) % 256, ids // 65536), axis=-1).astype(np.uint8)
            Image.fromarray(rgb).save(folder / "panoptic_masks" / (name + ".png"))
            segments = []
            for sid in sorted(set(ids.flat) - {0}):
                ys, xs = np.nonzero(ids == sid)
                segment = {"id": int(sid), "category_id": int(sid % 256),
                           "area": len(xs), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)],
                           "iscrowd": int(sid == 196620)}
                if sid == 131086:
                    segment["ignore"] = 1
                segments.append(segment)
            annotations.append({"image_id": iid, "file_name": name + ".png", "segments_info": segments})
        data = {"images": images, "annotations": annotations, "categories": cats}
        (folder / "panoptic_annotations.json").write_text(json.dumps(data))
        return data

    def converted(self, source=None):
        data = self.source if source is None else source
        return convert_split(data, self.root / "lars_v1.0.0_annotations/val/panoptic_masks",
                             {im["id"] for im in data["images"]}, 1)

    def check(self, converted=None, **kwargs):
        self.output.write_text(json.dumps(self.converted() if converted is None else converted))
        return verify(self.root, self.output, expected_images=2, expected_instances=3, **kwargs)

    def test_pixel_exact_shapes_empty_image_and_flags(self):
        result = self.check()
        self.assertEqual(result["difference_pixels"], 0)
        self.assertEqual(result["minimum_mask_iou"], 1)
        self.assertEqual(result["images_without_things"], 1)
        self.assertEqual(result["crowd_instances"], 1)
        self.assertEqual(result["explicitly_ignored_instances"], 1)
        self.assertEqual(result["void_pixels_excluded"], 1)

    def test_compressed_rle_and_compatibility_alias(self):
        for sid in (65547, 131086, 196620):
            original = self.mask == sid
            rle = binary_mask_to_coco_rle(original)
            self.assertIsInstance(rle["counts"], str)
            self.assertEqual(rle, binary_mask_to_uncompressed_rle(original))
            np.testing.assert_array_equal(mask_utils.decode(rle), original)

    def test_rgb_encoding_is_segment_id_not_prediction_instance_id(self):
        rgb = np.array([[[11, 1, 2]]], dtype=np.uint8)
        self.assertEqual(int(panoptic_rgb_to_id(rgb)[0, 0]), 131339)
        self.assertNotEqual(int(panoptic_rgb_to_id(rgb)[0, 0]), 1 * 256 + 2)

    def test_missing_png(self):
        (self.root / "lars_v1.0.0_annotations/val/panoptic_masks/val_1.png").unlink()
        with self.assertRaises(FileNotFoundError):
            self.converted()

    def test_missing_segment(self):
        data = copy.deepcopy(self.source)
        data["annotations"][0]["segments_info"][1]["id"] = 999
        with self.assertRaisesRegex(ValueError, "segment IDs"):
            self.converted(data)

    def test_bad_dimensions(self):
        data = copy.deepcopy(self.source)
        data["images"][0]["width"] = 99
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.converted(data)

    def test_missing_panoptic_record(self):
        data = copy.deepcopy(self.source)
        data["annotations"].pop()
        with self.assertRaisesRegex(ValueError, "Missing panoptic"):
            self.converted(data)

    def test_source_area_bbox_mismatch(self):
        for field in ("area", "bbox"):
            data = copy.deepcopy(self.source)
            segment = next(s for s in data["annotations"][0]["segments_info"] if s["category_id"] == 11)
            segment[field] = 2 if field == "area" else [0, 0, 2, 2]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "area/bbox"):
                self.converted(data)

    def test_verifier_rejects_corruption(self):
        valid = self.converted()
        for kind in ("missing", "duplicate", "category", "area", "bbox", "crowd", "ignore", "polygon", "pixel", "empty_image", "filename", "size"):
            data = copy.deepcopy(valid)
            ann = data["annotations"][1]
            if kind == "missing": data["annotations"].pop()
            elif kind == "duplicate": data["annotations"].append({**ann, "id": 999})
            elif kind == "category": ann["category_id"] = 11
            elif kind == "area": ann["area"] += 1
            elif kind == "bbox": ann["bbox"][2] += 1
            elif kind == "crowd": ann["iscrowd"] = 1
            elif kind == "ignore": ann["ignore"] = 0
            elif kind == "polygon": ann["segmentation"] = [[0, 0, 1, 0, 1, 1]]
            elif kind == "pixel":
                decoded = mask_utils.decode(ann["segmentation"])
                decoded[1, 1] = 0
                ann["segmentation"] = binary_mask_to_coco_rle(decoded)
            elif kind == "empty_image": data["images"].pop()
            elif kind == "filename": data["images"][0]["file_name"] = "wrong.jpg"
            elif kind == "size": ann["segmentation"]["size"] = [10, 11]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.check(data)

    def test_verifier_checks_original_png_and_counts(self):
        self.check()
        with self.assertRaisesRegex(ValueError, "Expected 1107"):
            verify(self.root, self.output, expected_instances=1107)
        png = self.root / "lars_v1.0.0_annotations/val/panoptic_masks/val_1.png"
        with Image.open(png) as im: rgb = np.array(im)
        rgb[0, 0] = [3, 0, 0]
        Image.fromarray(rgb).save(png)
        with self.assertRaisesRegex(ValueError, "segment IDs"):
            verify(self.root, self.output)
        Image.fromarray(np.zeros((2, 2, 3), np.uint8)).save(png)
        with self.assertRaisesRegex(ValueError, "shape/type"):
            verify(self.root, self.output)
        png.unlink()
        with self.assertRaises(FileNotFoundError):
            verify(self.root, self.output)

    def run_cli(self, *args):
        output = self.root / "cli"
        argv = ["prepare_lars_coco.py", "--lars-root", str(self.root), "--output-dir", str(output), *args]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()): main()
        return output

    def test_cli_official_train_val_isolation(self):
        output = self.run_cli("--use-official-val")
        self.assertEqual(verify(self.root, output / "val.json", expected_images=2, expected_instances=3)["status"], "PASS")
        train = json.loads((output / "train.json").read_text())
        self.assertEqual({i["id"] for i in train["images"]}, {101})

    def test_cli_nonofficial_options_cannot_pass_full_verification(self):
        for args in (("--no-use-official-val",), ("--min-area", "2"), ("--limit-images", "1")):
            output = self.run_cli(*args)
            with self.subTest(args=args), self.assertRaises(ValueError):
                verify(self.root, output / "val.json", expected_images=2, expected_instances=3)

    def test_cli_skip_does_not_write_train_or_val(self):
        output = self.run_cli("--skip-train-val")
        self.assertFalse((output / "val.json").exists())
        self.assertFalse((output / "train.json").exists())

    def test_verifier_cli(self):
        self.check()
        argv = ["verify_lars_instance_gt.py", "--lars-root", str(self.root),
                "--converted-json", str(self.output), "--split", "val",
                "--expected-images", "2", "--expected-instances", "3"]
        capture = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(capture): verify_main()
        self.assertEqual(json.loads(capture.getvalue())["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
