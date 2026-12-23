"""Filter static components using their semantic evidence and geometry."""

import numpy as np
from scipy.special import expit
from .features import NAMES, features


def validate(model):
    if model["features"] != NAMES or model["threshold"] != 0.8:
        raise ValueError("Unexpected static features or threshold")
    for key in ("mean", "scale", "coef"):
        v = np.asarray(model[key])
        if v.shape != (len(NAMES),) or not np.isfinite(v).all():
            raise ValueError(f"Invalid static calibrator {key}")
    if min(model["scale"]) <= 0 or not np.isfinite(model["intercept"]):
        raise ValueError("Invalid static calibration parameters")


def refine(panoptic, raw_evidence, model):
    if raw_evidence.shape != (3, *panoptic.shape[:2]):
        raise ValueError("Expected raw evidence with shape 3,H,W")
    labels, x, _ = features(panoptic, raw_evidence[:, panoptic[:, :, 0] == 1])
    p = expit(
        ((x - np.asarray(model["mean"])) / np.asarray(model["scale"]))
        @ np.asarray(model["coef"])
        + model["intercept"]
    )
    remove = p < model["threshold"]
    remove[0] = False
    result = panoptic.copy()
    result[remove[labels], 0] = 3
    assert np.array_equal(
        result[panoptic[:, :, 0] != 1], panoptic[panoptic[:, :, 0] != 1]
    )
    assert np.array_equal(result[:, :, 1:], panoptic[:, :, 1:])
    return result
