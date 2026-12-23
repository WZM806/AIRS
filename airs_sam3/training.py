"""Shared CLI and update schedule for LaRS training."""

import argparse
import math
import os
from pathlib import Path

from .weights import ROOT, OFFICIAL, digest, run_identity

STEPS = 1017


def lr_for_update(update):
    """One-based AdamW step. The 21-epoch run stops partway through the cosine."""
    if not isinstance(update, int) or update < 1:
        raise ValueError("Updates start at 1")
    if update <= 12204:
        return 5e-5
    if update >= 36612:
        return 1e-6
    t = (update - 12205) / (36612 - 12205)
    return 1e-6 + (5e-5 - 1e-6) * (1 + math.cos(math.pi * t)) / 2


def install_schedule(trainer):
    opt = trainer.optim.optimizer
    start = trainer.epoch * STEPS
    steps = {int(v["step"]) for v in opt.state.values()}
    if trainer.optim.schedulers is not None or steps != ({start} if start else set()):
        raise ValueError("Unexpected optimizer or resume step")
    counter = [start]

    def before_step(optimizer, args, kwargs):
        counter[0] += 1
        for group in optimizer.param_groups:
            group["lr"] = lr_for_update(counter[0])

    opt.register_step_pre_hook(before_step)
    return counter


def configure(description):
    from omegaconf import OmegaConf
    from sam3.train.utils.train_utils import register_omegaconf_resolvers

    p = argparse.ArgumentParser(description=description)
    for key in (
        "sam3-checkpoint",
        "images",
        "annotations",
        "difficulty-csv",
        "data",
        "output",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume a trusted rolling checkpoint in this output directory",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs and instantiate the training data loader only",
    )
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run two optimizer updates without saving weights",
    )
    args = p.parse_args()
    if args.smoke_test and (args.resume or args.check_only):
        p.error("Smoke tests require a fresh training run")
    paths = dict(
        AIRS_REPO=ROOT,
        SAM3_CHECKPOINT=args.sam3_checkpoint,
        LARS_IMAGES=args.images,
        LARS_ANNOTATIONS=args.annotations,
        AIRS_DIFFICULTY_CSV=args.difficulty_csv,
        AIRS_DATA=args.data,
        AIRS_OUTPUT=args.output,
    )
    for key, path in paths.items():
        if key != "AIRS_OUTPUT" and not path.exists():
            p.error(f"Missing {path}")
        os.environ[key] = str(path.resolve())
    if digest(args.sam3_checkpoint) != OFFICIAL:
        p.error("Expected the official SAM3 checkpoint listed in the model card")
    register_omegaconf_resolvers()
    cfg = OmegaConf.load(ROOT / "configs/airs_sam3.yaml")
    OmegaConf.resolve(cfg)
    cfg.trainer.seed_value = args.seed
    cfg.trainer.airs_run = run_identity(args.seed)
    if args.check_only:
        from hydra.utils import instantiate

        data = instantiate(cfg.trainer.data.train)
        check_data(data)
        print("OK: 2,034 Train images, 1,017 updates/epoch")
        raise SystemExit(0)
    out = args.output
    args.rolling = out / "checkpoints/checkpoint.pt"
    config_path = out / "config_resolved.yaml"
    if args.resume:
        if not args.rolling.is_file() or OmegaConf.load(config_path) != cfg:
            p.error("Resume requires the original configuration and checkpoint.pt")
    else:
        if out.exists() and any(out.iterdir()):
            p.error("Use a new output directory or --resume")
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, config_path)
    return args, cfg


def check_data(data):
    if len(data.dataset) != 2034 or len(data.get_loader(epoch=0)) != STEPS:
        raise ValueError("Expected 2,034 training images and 1,017 updates per epoch")
