"""Strict model assembly for the AIRS adapter and local training outputs."""

import hashlib
import json
from pathlib import Path

import torch
from .calibration.component import validate

ROOT = Path(__file__).resolve().parents[1]
ORDER = [11, 12, 13, 14, 15, 16, 17, 19, "background"]
OFFICIAL = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_weights(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if set(state) != {"airs", "category_head", "static_calibrator"}:
        raise ValueError("Expected AIRS.pth")
    head = state["category_head"]
    if head["category_order"] != ORDER:
        raise ValueError("Category order mismatch")
    for key in ("mean", "std"):
        t = head[key]
        if t.shape != (37,) or not torch.isfinite(t).all():
            raise ValueError(f"Invalid category feature {key}")
        head[key] = t.numpy()
    if (head["std"] <= 0).any():
        raise ValueError("Invalid feature standard deviation")
    validate(state["static_calibrator"])
    return state


def install(model, tensors):
    current = model.state_dict()
    keys = {k for k in current if k.startswith("airs_module.")}
    if not keys or keys != set(tensors):
        raise ValueError(
            f"Wrong model state: missing {sorted(keys - set(tensors))[:3]}, unexpected {sorted(set(tensors) - keys)[:3]}"
        )
    for k, t in tensors.items():
        if current[k].shape != t.shape or current[k].dtype != t.dtype:
            raise ValueError(f"Shape or dtype mismatch for {k}")
    model.load_state_dict(tensors, strict=False)


def assemble(model, args, need_head):
    if args.weights:
        state = load_weights(args.weights)
        install(model, state["airs"])
        return state["category_head"], state["static_calibrator"]
    # Native checkpoints contain NumPy RNG state. Use only trusted local runs.
    ck = torch.load(args.airs_checkpoint, map_location="cpu", weights_only=False)
    if ck.get("epoch") != 21:
        raise ValueError("Expected epoch 21 AIRS")
    if ck.get("airs_run") != run_identity(args.seed):
        raise ValueError(
            "Expected AIRS trained on the official SAM3 checkpoint with the selected seed"
        )
    install(model, ck["model"])
    if need_head:
        head = torch.load(
            args.category_checkpoint, map_location="cpu", weights_only=False
        )
        if head["category_order"] != ORDER:
            raise ValueError("Category order mismatch")
        path = args.static_calibrator
        if not path:
            return head, None
        if Path(path).suffix == ".json":
            calibrator = json.loads(Path(path).read_text())
            validate(calibrator)
        else:
            calibrator = load_weights(path)["static_calibrator"]
        return head, calibrator
    return None, None


def run_identity(seed):
    return {"seed": seed, "sam3_sha256": OFFICIAL}
