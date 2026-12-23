"""Strict mask-logit/probability contract shared by AIRS-SAM3 inference paths."""

from __future__ import annotations

import torch


def assert_mask_logits(mask_logits: torch.Tensor, *, source_name: str = "mask_logits") -> None:
    """Validate raw mask logits without clamping them to a probability range."""
    if "prob" in source_name.lower():
        raise AssertionError(f"{source_name} is a probability source, not raw mask logits")
    if not isinstance(mask_logits, torch.Tensor):
        raise TypeError(f"{source_name} must be a torch.Tensor")
    if not mask_logits.is_floating_point():
        raise TypeError(f"{source_name} must be floating point")
    if not torch.isfinite(mask_logits).all():
        raise AssertionError(f"{source_name} contains NaN or Inf")


def assert_mask_probabilities(
    mask_probabilities: torch.Tensor,
    *,
    source_name: str = "mask_probabilities",
) -> None:
    if "logit" in source_name.lower():
        raise AssertionError(f"{source_name} is a logit source, not mask probabilities")
    if not isinstance(mask_probabilities, torch.Tensor):
        raise TypeError(f"{source_name} must be a torch.Tensor")
    if not mask_probabilities.is_floating_point():
        raise TypeError(f"{source_name} must be floating point")
    if not torch.isfinite(mask_probabilities).all():
        raise AssertionError(f"{source_name} contains NaN or Inf")
    if mask_probabilities.numel() and (
        float(mask_probabilities.min()) < 0.0 or float(mask_probabilities.max()) > 1.0
    ):
        raise AssertionError(f"{source_name} must remain in [0, 1]")


def mask_logits_to_probabilities(
    mask_logits: torch.Tensor,
    *,
    source_name: str = "mask_logits",
) -> torch.Tensor:
    """The only permitted raw-mask sigmoid conversion in image inference."""
    assert_mask_logits(mask_logits, source_name=source_name)
    probabilities = torch.sigmoid(mask_logits)
    assert_mask_probabilities(probabilities, source_name="mask_probabilities")
    return probabilities


def reject_probability_resigmoid(
    mask_probabilities: torch.Tensor,
    *,
    source_name: str = "mask_probabilities",
) -> None:
    """Fail loudly when code attempts to treat a probability tensor as logits."""
    assert_mask_probabilities(mask_probabilities, source_name=source_name)
    raise AssertionError(
        f"double sigmoid prohibited: {source_name} is already a probability tensor in [0, 1]"
    )
