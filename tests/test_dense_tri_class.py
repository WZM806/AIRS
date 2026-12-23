import unittest

import numpy as np
import torch
from PIL import Image as PILImage

from sam3.train.data.sam3_image_dataset import Datapoint, Image
from sam3.train.loss.sam3_loss import dense_tri_class_alignment_loss
from sam3.train.loss.sam3_loss import dense_tri_class_boundary_loss
from sam3.train.loss.sam3_loss import dense_tri_class_obstacle_fp_focal_loss
from sam3.train.loss.sam3_loss import AirsSam3LossWrapper
from sam3.train.loss.sam3_loss import dense_tri_class_obstacle_priority_loss
from sam3.train.loss.sam3_loss import dense_tri_class_obstacle_priority_mask
from sam3.train.transforms.basic_for_api import ToTensorAPI, pad, resize


class TestDenseTriClass(unittest.TestCase):
    def test_obstacle_priority_components(self):
        targets = torch.zeros(1, 6, 6, dtype=torch.long)
        masks = torch.zeros(3, 6, 6, dtype=torch.bool)
        masks[0, :2, :2] = True
        masks[1, :3, 3:] = True
        masks[2, 3:, :3] = True
        o2o = (
            torch.tensor([0, 0]),
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
        )
        terms = dense_tri_class_obstacle_priority_mask(
            targets,
            masks,
            torch.tensor([3]),
            torch.ones(3, dtype=torch.bool),
            (o2o, None),
            small_area_threshold=4,
        )
        self.assertEqual(terms["small_mask"].sum().item(), 4)
        self.assertEqual(terms["unmatched_mask"].sum().item(), 9)
        self.assertEqual(terms["dense_only_mask"].sum().item(), 14)
        self.assertEqual(terms["mask"].sum().item(), 27)

    def test_obstacle_priority_loss_is_finite_and_backpropagates(self):
        logits = torch.randn(1, 3, 3, 3, requires_grad=True)
        targets = torch.zeros(1, 3, 3, dtype=torch.long)
        priority = torch.zeros_like(targets, dtype=torch.bool)
        priority[:, :2, :2] = True
        terms = dense_tri_class_obstacle_priority_loss(logits, targets, priority)
        self.assertTrue(torch.isfinite(terms["total"]).item())
        self.assertEqual(terms["priority_pixels"].item(), 4)
        terms["total"].backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_obstacle_priority_unmatched_uses_o2o_o2m_union(self):
        targets = torch.zeros(1, 4, 4, dtype=torch.long)
        masks = torch.zeros(2, 4, 4, dtype=torch.bool)
        masks[0, :2, :2] = True
        masks[1, 2:, 2:] = True
        o2o = (torch.tensor([0]), torch.tensor([0]), torch.tensor([0]))
        o2m = (torch.tensor([0]), torch.tensor([0]), torch.tensor([1]))
        terms = dense_tri_class_obstacle_priority_mask(
            targets,
            masks,
            torch.tensor([2]),
            torch.ones(2, dtype=torch.bool),
            (o2o, o2m),
            small_area_threshold=1,
        )
        self.assertEqual(terms["unmatched_mask"].sum().item(), 0)

    def test_obstacle_priority_maps_multiple_target_groups_to_one_image(self):
        targets = torch.zeros(1, 4, 4, dtype=torch.long)
        masks = torch.zeros(2, 4, 4, dtype=torch.bool)
        masks[0, :2, :2] = True
        masks[1, 2:, 2:] = True
        matched = (
            torch.tensor([0, 1]),
            torch.tensor([0, 0]),
            torch.tensor([0, 1]),
        )
        terms = dense_tri_class_obstacle_priority_mask(
            targets,
            masks,
            torch.tensor([1, 1]),
            torch.ones(2, dtype=torch.bool),
            (matched, None),
            target_img_ids=torch.tensor([0, 0]),
            small_area_threshold=1,
        )
        self.assertEqual(terms["dense_only_mask"].sum().item(), 8)
        self.assertEqual(terms["unmatched_mask"].sum().item(), 0)

    def test_obstacle_priority_accepts_empty_packed_instances(self):
        targets = torch.zeros(1, 4, 4, dtype=torch.long)
        terms = dense_tri_class_obstacle_priority_mask(
            targets,
            torch.empty(0),
            torch.tensor([0]),
            torch.empty(0, dtype=torch.bool),
            ((torch.empty(0, dtype=torch.long),) * 2 + (None,), None),
            target_img_ids=torch.tensor([0]),
        )
        self.assertEqual(terms["dense_only_mask"].sum().item(), 16)
        self.assertEqual(terms["mask"].sum().item(), 16)

    def test_obstacle_priority_loss_is_zero_without_priority_pixels(self):
        logits = torch.randn(1, 3, 2, 2, requires_grad=True)
        targets = torch.ones(1, 2, 2, dtype=torch.long)
        terms = dense_tri_class_obstacle_priority_loss(
            logits, targets, torch.zeros_like(targets, dtype=torch.bool)
        )
        self.assertEqual(terms["total"].item(), 0.0)
        terms["total"].backward()
        self.assertEqual(logits.grad.abs().sum().item(), 0.0)

    def test_obstacle_priority_weight_zero_is_exact_p22_parity(self):
        wrapper = AirsSam3LossWrapper(
            loss_fns_find=[],
            normalization="none",
            require_nonzero_main_loss=False,
        )
        dense_logits = torch.randn(1, 3, 2, 2)
        dense_targets = torch.tensor([[[0, 1], [2, 0]]])
        base = {
            "pred_logits": torch.zeros(1, 1, 1),
            "indices": (torch.tensor([0]), torch.tensor([0]), None),
            "dense_tri_class_logits": dense_logits,
            "dense_tri_class_targets": dense_targets,
            "dense_tri_class_dice_weight": 1.0,
            "dense_tri_class_loss_weight": 1.0,
            "dense_tri_class_boundary_weight": 0.2,
        }
        targets = {
            "num_boxes": torch.tensor([1]),
            "masks": torch.ones(1, 2, 2, dtype=torch.bool),
            "is_valid_mask": torch.ones(1, dtype=torch.bool),
        }
        missing = wrapper.compute_loss(dict(base), targets)["core_loss"]
        zero = dict(base)
        zero["dense_tri_class_obstacle_priority_weight"] = 0.0
        explicit_zero = wrapper.compute_loss(zero, targets)["core_loss"]
        self.assertTrue(torch.equal(missing, explicit_zero))

    def test_obstacle_fp_focal_targets_only_valid_water_sky(self):
        logits = torch.zeros(1, 3, 2, 4, requires_grad=True)
        targets = torch.tensor([[[0, 1, 2, 255], [0, 1, 2, 255]]])
        terms = dense_tri_class_obstacle_fp_focal_loss(logits, targets)
        self.assertTrue(torch.isfinite(terms["total"]).item())
        self.assertEqual(terms["negative_pixels"].item(), 4)
        self.assertAlmostEqual(
            terms["mean_obstacle_probability"].item(), 1.0 / 3.0, places=6
        )
        self.assertEqual(terms["hard_negative_fraction"].item(), 0.0)
        terms["total"].backward()
        self.assertGreater(logits.grad[:, 0].abs().sum().item(), 0.0)

    def test_boundary_loss_honors_ignore_and_backpropagates(self):
        logits = torch.randn(1, 3, 8, 8, requires_grad=True)
        targets = torch.zeros(1, 8, 8, dtype=torch.long)
        targets[:, :, 3:6] = 1
        targets[:, :, 6:] = 2
        targets[:, :2, :2] = 255
        terms = dense_tri_class_boundary_loss(logits, targets)
        self.assertTrue(torch.isfinite(terms["total"]).item())
        self.assertEqual(tuple(terms["per_class"].shape), (3,))
        self.assertGreater(terms["valid_boundary_pixels"].item(), 0)
        terms["total"].backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_dense_loss_honors_ignore_and_backpropagates(self):
        logits = torch.randn(1, 3, 2, 2, requires_grad=True)
        targets = torch.tensor([[[0, 1, 2, 255], [0, 1, 2, 255]]])
        terms = dense_tri_class_alignment_loss(logits, targets, dice_weight=1.0)
        self.assertTrue(torch.isfinite(terms["total"]).item())
        self.assertEqual(terms["valid_pixels"].item(), 6)
        self.assertEqual(terms["class_pixels"].tolist(), [2, 2, 2])
        terms["total"].backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_dense_target_uses_nearest_resize_and_ignore_padding(self):
        rgb = PILImage.fromarray(np.zeros((2, 3, 3), dtype=np.uint8))
        label = PILImage.fromarray(
            np.asarray([[0, 1, 2], [2, 1, 0]], dtype=np.uint8)
        )
        datapoint = Datapoint(
            find_queries=[],
            images=[
                Image(
                    data=rgb,
                    objects=[],
                    size=(2, 3),
                    dense_semantic_label=label,
                )
            ],
        )
        datapoint = resize(datapoint, 0, (4, 6))
        self.assertEqual(
            set(np.unique(np.asarray(datapoint.images[0].dense_semantic_label))),
            {0, 1, 2},
        )
        datapoint = pad(datapoint, 0, (1, 2, 3, 4))
        datapoint = ToTensorAPI()(datapoint)
        dense = datapoint.images[0].dense_semantic_label
        self.assertEqual(dense.dtype, torch.long)
        self.assertIn(255, dense.unique().tolist())
        self.assertEqual(tuple(dense.shape), tuple(datapoint.images[0].data.shape[-2:]))


if __name__ == "__main__":
    unittest.main()
