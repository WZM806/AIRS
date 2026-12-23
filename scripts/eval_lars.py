"""Score complete LaRS Val panoptic predictions with the pinned official evaluator."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

REVISION = "204edd41a04cb5d3f1be8b40fab37f7a7008f8ec"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("evaluator", "predictions", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--lars-root", type=Path)
    source.add_argument("--config", type=Path, help="Custom official Val config")
    args = parser.parse_args()
    repo = args.evaluator.resolve()

    def git(*cmd):
        return subprocess.check_output(
            ["git", "-C", str(repo), *cmd], text=True
        ).strip()

    if git("rev-parse", "HEAD") != REVISION or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Expected an unmodified LaRS evaluator at " + REVISION)
    path = args.config or Path(__file__).resolve().parents[1] / "configs/lars_eval.yaml"
    cfg = yaml.safe_load(path.read_text())
    if args.lars_root:
        cfg["PATHS"]["DATASET_ROOT"] = str(
            args.lars_root.resolve() / "lars_v1.0.0_annotations/val"
        )
    val = Path(cfg["PATHS"]["DATASET_ROOT"]).resolve()
    if val.name != "val" or cfg["MODE"] != "panoptic":
        raise ValueError("Expected LaRS Val panoptic evaluation")
    names = sorted(
        Path(x["file_name"]).stem
        for x in json.loads((val / "panoptic_annotations.json").read_text())["images"]
    )
    if (
        len(names) != 198
        or sorted(p.stem for p in args.predictions.glob("*.png")) != names
    ):
        raise ValueError("Expected exactly the 198 official Val predictions")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    subset = dest / "images.txt"
    subset.write_text("".join(name + "\n" for name in names))
    cfg["DATASET"]["SUBSET_LIST"] = str(subset)
    config = dest / "eval.yaml"
    config.write_text(yaml.safe_dump(cfg))
    sys.path.insert(0, str(repo))
    from lars_eval import PanopticEvaluator
    from lars_eval.config import get_cfg

    PanopticEvaluator(get_cfg(str(config))).evaluate(
        str(args.predictions), str(dest), display_name="AIRS-SAM3"
    )


if __name__ == "__main__":
    main()
