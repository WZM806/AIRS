# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import torch
import torch.nn.functional as F
from sam3.model.model_misc import SAM3Output
from sam3.train.utils.distributed import get_world_size

from .loss_fns import CORE_LOSS_KEY, Det2TrkAssoc, Masks


def dense_tri_class_alignment_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    dice_weight: float = 1.0,
    ignore_index: int = 255,
):
    """Cross-entropy plus soft Dice on aligned LaRS tri-class logits."""
    if logits.ndim != 4 or logits.shape[1] != 3:
        raise RuntimeError(f"Expected P21 logits [B,3,H,W], got {tuple(logits.shape)}")
    if targets.ndim != 3 or targets.shape[0] != logits.shape[0]:
        raise RuntimeError(
            f"P21 target/logit batch mismatch: {tuple(targets.shape)} vs "
            f"{tuple(logits.shape)}"
        )
    targets = targets.long()
    valid = targets != ignore_index
    if not bool(valid.any()):
        raise RuntimeError("P21 batch contains no valid semantic pixels")
    logits_full = F.interpolate(
        logits.float(),
        size=targets.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    cross_entropy = F.cross_entropy(
        logits_full,
        targets,
        ignore_index=ignore_index,
    )
    safe_targets = targets.masked_fill(~valid, 0)
    one_hot = F.one_hot(safe_targets, num_classes=3).permute(0, 3, 1, 2)
    valid_float = valid[:, None].float()
    target_float = one_hot.float() * valid_float
    probabilities = logits_full.softmax(dim=1) * valid_float
    intersection = (probabilities * target_float).flatten(2).sum(2)
    denominator = (
        probabilities.flatten(2).sum(2) + target_float.flatten(2).sum(2)
    )
    dice = (
        1.0 - (2.0 * intersection + 1.0e-6) / (denominator + 1.0e-6)
    ).mean()
    total = cross_entropy + float(dice_weight) * dice
    return {
        "cross_entropy": cross_entropy,
        "dice": dice,
        "total": total,
        "valid_pixels": valid.sum(),
        "class_pixels": torch.stack([(targets == i).sum() for i in range(3)]),
    }


def dense_tri_class_boundary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = 255,
):
    """Differentiable tri-class Boundary Dice using a fixed 3x3 gradient."""
    if logits.ndim != 4 or logits.shape[1] != 3:
        raise RuntimeError(
            f"Expected P22 logits [B,3,H,W], got {tuple(logits.shape)}"
        )
    if targets.ndim != 3 or targets.shape[0] != logits.shape[0]:
        raise RuntimeError(
            f"P22 target/logit batch mismatch: {tuple(targets.shape)} vs "
            f"{tuple(logits.shape)}"
        )
    targets = targets.long()
    valid = targets != ignore_index
    if not bool(valid.any()):
        raise RuntimeError("P22 batch contains no valid semantic pixels")
    logits_full = F.interpolate(
        logits.float(),
        size=targets.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    safe_targets = targets.masked_fill(~valid, 0)
    target_probabilities = F.one_hot(
        safe_targets, num_classes=3
    ).permute(0, 3, 1, 2).float()
    probabilities = logits_full.softmax(dim=1)

    def morphological_gradient(values: torch.Tensor) -> torch.Tensor:
        maximum = F.max_pool2d(values, kernel_size=3, stride=1, padding=1)
        minimum = -F.max_pool2d(-values, kernel_size=3, stride=1, padding=1)
        return (maximum - minimum).clamp(0.0, 1.0)

    # Suppress the one-pixel halo around ignore regions so padding/void labels
    # cannot become artificial semantic boundaries.
    valid_neighborhood = (
        F.avg_pool2d(
            valid[:, None].float(),
            kernel_size=3,
            stride=1,
            padding=1,
        )
        >= 1.0 - 1.0e-6
    ).float()
    prediction_edges = morphological_gradient(probabilities) * valid_neighborhood
    target_edges = (
        morphological_gradient(target_probabilities) * valid_neighborhood
    )
    intersection = (prediction_edges * target_edges).flatten(2).sum(2)
    denominator = (
        prediction_edges.flatten(2).sum(2)
        + target_edges.flatten(2).sum(2)
    )
    per_class = 1.0 - (2.0 * intersection + 1.0e-6) / (
        denominator + 1.0e-6
    )
    return {
        "total": per_class.mean(),
        "per_class": per_class.mean(dim=0),
        "valid_boundary_pixels": valid_neighborhood.sum(),
    }


def dense_tri_class_obstacle_fp_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 2.0,
    ignore_index: int = 255,
):
    """Focal penalty for obstacle probability on valid water/sky pixels."""
    if logits.ndim != 4 or logits.shape[1] != 3:
        raise RuntimeError(
            f"Expected P30 logits [B,3,H,W], got {tuple(logits.shape)}"
        )
    if targets.ndim != 3 or targets.shape[0] != logits.shape[0]:
        raise RuntimeError(
            f"P30 target/logit batch mismatch: {tuple(targets.shape)} vs "
            f"{tuple(logits.shape)}"
        )
    if float(gamma) < 0.0:
        raise ValueError("P30 focal gamma must be nonnegative")
    targets = targets.long()
    negative_mask = (targets != ignore_index) & (targets != 0)
    if not bool(negative_mask.any()):
        raise RuntimeError("P30 batch contains no valid water/sky negatives")
    logits_full = F.interpolate(
        logits.float(),
        size=targets.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    obstacle_probability = logits_full.softmax(dim=1)[:, 0]
    negative_probability = obstacle_probability[negative_mask].clamp(
        min=0.0, max=1.0 - 1.0e-6
    )
    per_pixel = negative_probability.pow(float(gamma)) * (
        -torch.log1p(-negative_probability)
    )
    return {
        "total": per_pixel.mean(),
        "negative_pixels": negative_mask.sum(),
        "mean_obstacle_probability": negative_probability.mean(),
        "hard_negative_fraction": (negative_probability >= 0.5).float().mean(),
    }


P31_SMALL_INSTANCE_AREA_THRESHOLD = 1024


def dense_tri_class_obstacle_priority_mask(
    targets: torch.Tensor,
    instance_masks: torch.Tensor,
    num_boxes: torch.Tensor,
    is_valid_mask: torch.Tensor,
    matcher_indices,
    *,
    target_img_ids: torch.Tensor = None,
    small_area_threshold: int = P31_SMALL_INSTANCE_AREA_THRESHOLD,
    ignore_index: int = 255,
):
    """Build the fixed P31 small/crowd/unmatched obstacle priority mask."""
    if targets.ndim != 3:
        raise RuntimeError(f"Expected P31 targets [B,H,W], got {tuple(targets.shape)}")
    if instance_masks.numel() == 0:
        instance_masks = instance_masks.new_zeros((0, *targets.shape[-2:]))
    elif instance_masks.ndim != 3:
        raise RuntimeError(
            f"Expected P31 instance masks [N,H,W], got {tuple(instance_masks.shape)}"
        )
    if instance_masks.shape[-2:] != targets.shape[-2:]:
        raise RuntimeError("P31 instance masks and dense targets must be spatially aligned")
    if num_boxes.ndim != 1:
        raise RuntimeError("P31 num_boxes must contain packed target-group sizes")
    if target_img_ids is None:
        if num_boxes.numel() != targets.shape[0]:
            raise RuntimeError("P31 requires target-group to image ids")
        target_img_ids = torch.arange(num_boxes.numel(), device=targets.device)
    if target_img_ids.ndim != 1 or target_img_ids.numel() != num_boxes.numel():
        raise RuntimeError("P31 target image ids must align with num_boxes")
    target_img_ids = target_img_ids.to(device=targets.device, dtype=torch.long)
    if target_img_ids.numel() > 0 and (
        int(target_img_ids.min().item()) < 0
        or int(target_img_ids.max().item()) >= targets.shape[0]
    ):
        raise RuntimeError("P31 target image id is outside the dense target batch")
    if int(num_boxes.sum().item()) != instance_masks.shape[0]:
        raise RuntimeError("P31 packed instance count does not match num_boxes")
    if is_valid_mask.numel() != instance_masks.shape[0]:
        raise RuntimeError("P31 validity mask does not match packed instances")
    if int(small_area_threshold) <= 0:
        raise ValueError("P31 small-instance area threshold must be positive")

    device = targets.device
    masks = instance_masks.to(device=device).bool()
    valid_instances = is_valid_mask.to(device=device).bool()
    matched = torch.zeros(masks.shape[0], dtype=torch.bool, device=device)
    for indices in matcher_indices:
        if indices is None:
            continue
        target_indices = indices[2]
        if target_indices is None:
            matched.fill_(True)
        elif target_indices.numel() > 0:
            matched[target_indices.to(device=device)] = True

    priority = torch.zeros_like(targets, dtype=torch.bool)
    small_component = torch.zeros_like(priority)
    unmatched_component = torch.zeros_like(priority)
    covered_component = torch.zeros_like(priority)
    offset = 0
    for group_idx, count_value in enumerate(num_boxes.detach().cpu().tolist()):
        image_idx = int(target_img_ids[group_idx].item())
        count = int(count_value)
        next_offset = offset + count
        image_masks = masks[offset:next_offset]
        image_valid = valid_instances[offset:next_offset]
        retained = image_masks[image_valid]
        if retained.shape[0] > 0:
            covered_component[image_idx] |= retained.any(dim=0)

        if count > 0:
            areas = image_masks.flatten(1).sum(1)
            small = image_valid & (areas <= int(small_area_threshold))
            unmatched = image_valid & ~matched[offset:next_offset]
            if bool(small.any()):
                small_component[image_idx] = image_masks[small].any(dim=0)
            if bool(unmatched.any()):
                unmatched_component[image_idx] = image_masks[unmatched].any(dim=0)
        offset = next_offset

    obstacle = (targets == 0) & (targets != ignore_index)
    dense_only_component = obstacle & ~covered_component
    priority = (
        small_component | unmatched_component | dense_only_component
    ) & obstacle
    return {
        "mask": priority,
        "small_mask": small_component & obstacle,
        "unmatched_mask": unmatched_component & obstacle,
        "dense_only_mask": dense_only_component,
    }


def dense_tri_class_obstacle_priority_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    priority_mask: torch.Tensor,
):
    """Positive obstacle NLL restricted to the fixed P31 priority region."""
    if logits.ndim != 4 or logits.shape[1] != 3:
        raise RuntimeError(f"Expected P31 logits [B,3,H,W], got {tuple(logits.shape)}")
    if priority_mask.shape != targets.shape:
        raise RuntimeError("P31 priority mask must match dense targets")
    logits_full = F.interpolate(
        logits.float(),
        size=targets.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    log_probability = logits_full.log_softmax(dim=1)[:, 0]
    if not bool(priority_mask.any()):
        return {
            "total": log_probability.sum() * 0.0,
            "priority_pixels": priority_mask.sum(),
        }
    return {
        "total": -log_probability[priority_mask].mean(),
        "priority_pixels": priority_mask.sum(),
    }


class DummyLoss(torch.nn.Module):
    """A dummy loss that always returns 0 (as a placeholder for eval)"""

    def __init__(
        self,
        core_loss_key: str = CORE_LOSS_KEY,
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__()
        self.core_loss_key = core_loss_key
        self.device = torch.device(device)

    def forward(self, *args, **kwargs):
        return {self.core_loss_key: torch.tensor(0.0, device=self.device)}

    def accumulate(self, out_dict):
        """
        Called by iterative losses.
        """
        if self.core_loss_key not in out_dict:
            out_dict[self.core_loss_key] = torch.tensor(0.0, device=self.device)
        return out_dict


class Sam3LossWrapper(torch.nn.Module):
    def __init__(
        self,
        loss_fns_find,
        normalization="global",
        matcher=None,
        o2m_matcher=None,
        o2m_weight=1.0,
        use_o2m_matcher_on_o2m_aux=True,
        loss_fn_semantic_seg=None,
        normalize_by_valid_object_num=False,
        normalize_by_stage_num=False,
        scale_by_find_batch_size=False,
    ):
        super().__init__()
        self.loss_fns_find = loss_fns_find
        assert normalization in ["global", "local", "none"]
        self.normalization = normalization
        self.normalize_by_valid_object_num = normalize_by_valid_object_num
        self.normalize_by_stage_num = normalize_by_stage_num
        self.matcher = matcher
        self.o2m_matcher = o2m_matcher
        self.o2m_weight = o2m_weight
        # whether to use the o2m matcher on the o2m queries in auxiliary outputs
        self.use_o2m_matcher_on_o2m_aux = use_o2m_matcher_on_o2m_aux
        self.loss_fn_semantic_seg = loss_fn_semantic_seg
        self.scale_by_find_batch_size = scale_by_find_batch_size

    def _get_num_boxes(self, targets):
        # the average number of target boxes for loss normalization
        if self.normalize_by_valid_object_num:
            # valid boxes are those with non-zero height and width
            # (while padded invisible boxes are )
            boxes_hw = targets["boxes"].view(-1, 4)  # cx, cy, w, h
            num_boxes = (boxes_hw[:, 2:] > 0).all(dim=-1).sum().float()
        else:
            num_boxes = targets["num_boxes"].sum().float()
        if self.normalization == "global":
            # AIRS-SAM3 modification begin
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(num_boxes)
                num_boxes = torch.clamp(num_boxes / get_world_size(), min=1)
            else:
                num_boxes = torch.clamp(num_boxes, min=1)
            # AIRS-SAM3 modification end
        elif self.normalization == "local":
            num_boxes = torch.clamp(num_boxes, min=1)
        elif self.normalization == "none":
            num_boxes = 1
        return num_boxes

    def compute_loss(self, nested_out, targets, return_match_indices=False):
        num_boxes = self._get_num_boxes(targets)
        o2m_out_is_valid = nested_out.get("o2m_out_is_valid", None)
        o2m_target_is_valid_padded = nested_out.get("o2m_target_is_valid_padded", None)

        # Get a list of outputs, including auxiliary and first stage outputs
        output_list = [(nested_out, "", False)]  # (out, suffix, is_aux)
        if "aux_outputs" in nested_out:
            output_list.extend(
                (aux_out, f"_aux_{i}", True)
                for i, aux_out in enumerate(nested_out["aux_outputs"])
            )
        if "first_stage" in nested_out:
            output_list.append((nested_out["first_stage"], "_fs", True))

        # Compute all the requested losses
        losses = {}
        total_core_loss = 0.0
        final_match_indices = None
        for out, suffix, is_aux in output_list:
            # o2o matcher indices need to be computed by the model (as the video model requires
            # a specific way of matching free and locked indices beyond just calling the matcher)
            indices = out["indices"]
            has_o2m_out = "pred_logits_o2m" in out
            if has_o2m_out:
                o2m_out = {
                    k[: -len("_o2m")]: v for k, v in out.items() if k.endswith("_o2m")
                }
                # o2m targets are the same as the o2o targets (assuming repeat=1)
                o2m_targets = targets
                if self.use_o2m_matcher_on_o2m_aux or not is_aux:
                    o2m_indices = self.o2m_matcher(
                        o2m_out,
                        o2m_targets,
                        out_is_valid=o2m_out_is_valid,
                        target_is_valid_padded=o2m_target_is_valid_padded,
                    )
                else:
                    o2m_indices = self.matcher(
                        o2m_out,
                        o2m_targets,
                        out_is_valid=o2m_out_is_valid,
                        target_is_valid_padded=o2m_target_is_valid_padded,
                    )
            if suffix == "":
                final_match_indices = (
                    indices,
                    o2m_indices if has_o2m_out else None,
                )

            for loss_fn in self.loss_fns_find:
                l_dict = loss_fn(
                    outputs=out,
                    targets=targets,
                    indices=indices,
                    num_boxes=num_boxes,
                    is_aux=is_aux,
                )
                total_core_loss += l_dict.pop(CORE_LOSS_KEY)
                losses.update({f"{k}{suffix}": v for k, v in l_dict.items()})

                compute_o2m_loss = has_o2m_out
                # a special handling to allow turning off mask loss in o2m
                # (to be compatible with the original implementation)
                if isinstance(loss_fn, Masks):
                    compute_o2m_loss = compute_o2m_loss and "pred_masks" in o2m_out
                if isinstance(loss_fn, Det2TrkAssoc):
                    compute_o2m_loss = False  # Det2TrkAssoc does not support o2m
                if compute_o2m_loss:
                    l_dict = loss_fn(
                        outputs=o2m_out,
                        targets=o2m_targets,
                        indices=o2m_indices,
                        num_boxes=num_boxes,
                        is_aux=is_aux,
                    )
                    for k in l_dict:
                        l_dict[k] *= self.o2m_weight
                    total_core_loss += l_dict.pop(CORE_LOSS_KEY)
                    losses.update({f"{k}{suffix}_o2m": v for k, v in l_dict.items()})

        losses[CORE_LOSS_KEY] = total_core_loss
        if return_match_indices:
            return losses, final_match_indices
        return losses

    def forward(self, find_stages: SAM3Output, find_targets):
        if find_stages.loss_stages is not None:
            find_targets = [find_targets[i] for i in find_stages.loss_stages]
        with SAM3Output.iteration_mode(
            find_stages, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE
        ) as find_stages:
            assert len(find_stages) == len(find_targets)
            total_losses = {}
            for stage_outputs, stage_targets in zip(find_stages, find_targets):
                stage_targets = [stage_targets] * len(stage_outputs)
                # If there are multiple steps within a stage, compute the loss for all of them (e.g. interactivity)
                for outputs, targets in zip(stage_outputs, stage_targets):
                    cur_losses = self.compute_loss(outputs, targets)

                    if self.loss_fn_semantic_seg is not None:
                        cur_losses_semantic = self.loss_fn_semantic_seg(
                            outputs, targets
                        )
                        cur_losses[CORE_LOSS_KEY] += cur_losses_semantic.pop(
                            CORE_LOSS_KEY
                        )
                        # make sure the semantic losses don't overlap with the find losses
                        assert set(cur_losses).isdisjoint(set(cur_losses_semantic))
                        cur_losses.update(cur_losses_semantic)

                    # Optionally, normalize the loss by the number of find stages (training video frames) so that
                    # image batches and video batches have similar loss scales. (Otherwise video batches would
                    # have a much higher loss scale due to summing the losses over all the find stages.)
                    if self.normalize_by_stage_num:
                        cur_losses[CORE_LOSS_KEY] /= len(find_stages)

                    if self.scale_by_find_batch_size:
                        bs = targets["num_boxes"].shape[0]
                        # sqrt scaling based on the "effective" batch size
                        cur_losses[CORE_LOSS_KEY] *= bs**0.5

                    for k, v in cur_losses.items():
                        if k not in total_losses:
                            total_losses[k] = v
                        else:
                            total_losses[k] += v

        return total_losses


# AIRS-SAM3 modification begin
class AirsSam3LossWrapper(Sam3LossWrapper):
    """SAM3 loss wrapper with auditable, bounded AIRS auxiliary losses."""

    DEFAULT_AIRS_WEIGHTS = {
        "loss_airs_ins": 1.0,
        "loss_airs_ref": 0.1,
        "loss_airs_distill": 0.5,
        "loss_airs_memory": 0.2,
        "loss_airs_consistency": 0.25,
    }

    def __init__(
        self,
        *args,
        airs_weight_dict=None,
        max_airs_aux_to_main_ratio=0.30,
        require_nonzero_main_loss=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.airs_weight_dict = dict(self.DEFAULT_AIRS_WEIGHTS)
        if airs_weight_dict is not None:
            self.airs_weight_dict.update(dict(airs_weight_dict))
        if not 0.0 <= float(max_airs_aux_to_main_ratio) <= 1.0:
            raise ValueError("max_airs_aux_to_main_ratio must be in [0, 1]")
        self.max_airs_aux_to_main_ratio = float(max_airs_aux_to_main_ratio)
        self.require_nonzero_main_loss = bool(require_nonzero_main_loss)

    def compute_loss(self, nested_out, targets):
        losses, matcher_indices = super().compute_loss(
            nested_out, targets, return_match_indices=True
        )
        main_core_loss = losses[CORE_LOSS_KEY]
        if not isinstance(main_core_loss, torch.Tensor):
            main_core_loss = torch.as_tensor(
                main_core_loss,
                device=nested_out["pred_logits"].device,
                dtype=torch.float32,
            )
            losses[CORE_LOSS_KEY] = main_core_loss
        instance_main_core_loss = main_core_loss
        dense_logits = nested_out.get("dense_tri_class_logits")
        dense_targets = nested_out.get("dense_tri_class_targets")
        if dense_logits is not None or dense_targets is not None:
            if not isinstance(dense_logits, torch.Tensor) or not isinstance(
                dense_targets, torch.Tensor
            ):
                raise RuntimeError("Incomplete P21 dense semantic tensors")
            dice_weight = float(nested_out["dense_tri_class_dice_weight"])
            loss_weight = float(nested_out["dense_tri_class_loss_weight"])
            dense_terms = dense_tri_class_alignment_loss(
                dense_logits,
                dense_targets,
                dice_weight=dice_weight,
            )
            dense_total = dense_terms["total"]
            dense_weighted = dense_total * loss_weight
            losses["raw_loss_dense_tri_ce"] = dense_terms["cross_entropy"].detach()
            losses["raw_loss_dense_tri_dice"] = dense_terms["dice"].detach()
            losses["raw_loss_dense_tri_total"] = dense_total.detach()
            losses["weighted_loss_dense_tri_total"] = dense_weighted.detach()
            losses["dense_tri_class_valid_pixels"] = dense_terms[
                "valid_pixels"
            ].detach()
            for class_id in range(3):
                losses[f"dense_tri_class_{class_id}_pixels"] = dense_terms[
                    "class_pixels"
                ][class_id].detach()
            boundary_weight = float(
                nested_out.get("dense_tri_class_boundary_weight", 0.0)
            )
            boundary_weighted = torch.zeros_like(dense_weighted)
            if boundary_weight > 0.0:
                boundary_terms = dense_tri_class_boundary_loss(
                    dense_logits,
                    dense_targets,
                )
                boundary_total = boundary_terms["total"]
                boundary_weighted = boundary_total * boundary_weight
                losses["raw_loss_dense_tri_boundary"] = boundary_total.detach()
                losses["weighted_loss_dense_tri_boundary"] = (
                    boundary_weighted.detach()
                )
                losses["dense_tri_boundary_valid_pixels"] = boundary_terms[
                    "valid_boundary_pixels"
                ].detach()
                for class_id in range(3):
                    losses[f"dense_tri_boundary_class_{class_id}"] = boundary_terms[
                        "per_class"
                    ][class_id].detach()
            obstacle_fp_weight = float(
                nested_out.get("dense_tri_class_obstacle_fp_weight", 0.0)
            )
            obstacle_fp_weighted = torch.zeros_like(dense_weighted)
            if obstacle_fp_weight > 0.0:
                obstacle_fp_terms = dense_tri_class_obstacle_fp_focal_loss(
                    dense_logits,
                    dense_targets,
                )
                obstacle_fp_total = obstacle_fp_terms["total"]
                obstacle_fp_weighted = obstacle_fp_total * obstacle_fp_weight
                losses["raw_loss_dense_tri_obstacle_fp"] = (
                    obstacle_fp_total.detach()
                )
                losses["weighted_loss_dense_tri_obstacle_fp"] = (
                    obstacle_fp_weighted.detach()
                )
                losses["dense_tri_obstacle_fp_negative_pixels"] = (
                    obstacle_fp_terms["negative_pixels"].detach()
                )
                losses["dense_tri_obstacle_fp_mean_probability"] = (
                    obstacle_fp_terms["mean_obstacle_probability"].detach()
                )
                losses["dense_tri_obstacle_fp_hard_fraction"] = (
                    obstacle_fp_terms["hard_negative_fraction"].detach()
                )
            obstacle_priority_weight = float(
                nested_out.get("dense_tri_class_obstacle_priority_weight", 0.0)
            )
            obstacle_priority_weighted = torch.zeros_like(dense_weighted)
            if obstacle_priority_weight > 0.0:
                if targets.get("masks") is None or targets.get("is_valid_mask") is None:
                    raise RuntimeError("P31 requires retained instance masks")
                priority_terms = dense_tri_class_obstacle_priority_mask(
                    dense_targets,
                    targets["masks"],
                    targets["num_boxes"],
                    targets["is_valid_mask"],
                    matcher_indices,
                    target_img_ids=nested_out.get(
                        "dense_tri_class_target_img_ids"
                    ),
                )
                priority_loss_terms = dense_tri_class_obstacle_priority_loss(
                    dense_logits,
                    dense_targets,
                    priority_terms["mask"],
                )
                obstacle_priority_total = priority_loss_terms["total"]
                obstacle_priority_weighted = (
                    obstacle_priority_total * obstacle_priority_weight
                )
                losses["raw_loss_dense_tri_obstacle_priority"] = (
                    obstacle_priority_total.detach()
                )
                losses["weighted_loss_dense_tri_obstacle_priority"] = (
                    obstacle_priority_weighted.detach()
                )
                for name in ("mask", "small_mask", "unmatched_mask", "dense_only_mask"):
                    losses[f"dense_tri_obstacle_priority_{name}_pixels"] = (
                        priority_terms[name].sum().detach()
                    )
            main_core_loss = (
                main_core_loss
                + dense_weighted.to(main_core_loss.dtype)
                + boundary_weighted.to(main_core_loss.dtype)
                + obstacle_fp_weighted.to(main_core_loss.dtype)
                + obstacle_priority_weighted.to(main_core_loss.dtype)
            )
            losses[CORE_LOSS_KEY] = main_core_loss

        if self.require_nonzero_main_loss and float(main_core_loss.detach().abs()) == 0.0:
            raise RuntimeError(
                "AIRS training received a zero main segmentation loss; refusing to "
                "optimize auxiliary losses alone"
            )
        losses["instance_main_seg_core_loss"] = instance_main_core_loss.detach()
        losses["main_seg_core_loss"] = main_core_loss.detach()

        airs_losses = nested_out.get("airs_losses", None)
        if not airs_losses:
            return losses

        configured_weighted = []
        for loss_name, loss_value in airs_losses.items():
            if loss_value is None:
                continue
            normalized_name = (
                loss_name if loss_name.startswith("loss_") else f"loss_{loss_name}"
            )
            losses[normalized_name] = loss_value
            losses[f"raw_{normalized_name}"] = loss_value.detach()
            weight = self.airs_weight_dict.get(normalized_name, 0.0)
            if weight != 0:
                weighted_value = loss_value * weight
                configured_weighted.append((normalized_name, weighted_value))
                losses[f"configured_weighted_{normalized_name}"] = weighted_value.detach()

        if not configured_weighted:
            return losses

        configured_aux_total = torch.stack(
            [value.float() for _, value in configured_weighted]
        ).sum()
        max_aux = main_core_loss.detach().abs().float() * self.max_airs_aux_to_main_ratio
        aux_scale = torch.clamp(
            max_aux / configured_aux_total.detach().abs().clamp_min(1.0e-12),
            max=1.0,
        )
        weighted_aux_total = configured_aux_total * aux_scale
        for normalized_name, weighted_value in configured_weighted:
            losses[f"weighted_{normalized_name}"] = (weighted_value * aux_scale).detach()
        losses["airs_aux_scale"] = aux_scale.detach()
        losses["airs_aux_configured_total"] = configured_aux_total.detach()
        losses["airs_aux_weighted_total"] = weighted_aux_total.detach()
        losses[CORE_LOSS_KEY] = main_core_loss + weighted_aux_total.to(main_core_loss.dtype)
        return losses
# AIRS-SAM3 modification end
