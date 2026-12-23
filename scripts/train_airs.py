"""Run 21 AIRS epochs on the frozen SAM3 image model."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/sam3")]


def main():
    from hydra.utils import instantiate
    from airs_sam3.training import configure, install_schedule, STEPS

    args, cfg = configure(__doc__)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(29610 + args.seed),
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
    )
    trainer = instantiate(cfg.trainer, _recursive_=False)
    if len(trainer.train_dataset.dataset) != 2034:
        raise ValueError("Unexpected Train pool")
    active = {n: p for n, p in trainer.model.named_parameters() if p.requires_grad}
    if (
        any(not n.startswith("airs_module.") for n in active)
        or sum(p.numel() for p in active.values()) != 2973956
    ):
        raise RuntimeError("Expected exactly 2,973,956 trainable AIRS parameters")
    counter = install_schedule(trainer)
    if args.smoke_test:
        from itertools import islice

        batch_list = list(islice(trainer.train_dataset.get_loader(epoch=0), 2))
        trainer.train_epoch(batch_list)
        if counter[0] != 2 or trainer.steps["train"] != 4:
            raise RuntimeError("Expected two updates and four microbatches")
        print("PASS: AIRS forward, backward and two AdamW updates")
        return
    trainer.run()
    if counter[0] != 21 * STEPS:
        raise RuntimeError("Expected 21,357 optimizer updates")


if __name__ == "__main__":
    main()
