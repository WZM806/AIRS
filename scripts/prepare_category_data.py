"""Apply original category supervision to Train-only cached candidates."""

import argparse, json, sys, gzip
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import numpy as np
    from PIL import Image
    from airs_sam3.category import labels

    annroot = Path(a.annotations)
    if annroot.name.lower() != "train":
        raise ValueError("The annotation directory must be the official Train split")
    from airs_sam3.split import train_split

    official = json.loads((annroot / "panoptic_annotations.json").read_text())
    annotations = {Path(r["file_name"]).stem: r for r in official["annotations"]}
    split = train_split(official)
    cache = Path(a.cache)
    dest = Path(a.output)
    dest.mkdir(parents=True, exist_ok=True)
    for part in ["train", "calibration"]:
        zs = []
        xs = []
        ys = []
        for row in split:
            if row["partition"] != part:
                continue
            stem = Path(row["file_name"]).stem
            with gzip.open(cache / f"{stem}.json.gz", "rt", encoding="utf-8") as f:
                candidates = json.load(f)
            with np.load(cache / f"{stem}.npz") as f:
                z, x = f["Z"], f["X"]
            rgb = np.asarray(
                Image.open(annroot / "panoptic_masks" / f"{stem}.png")
            ).astype(np.int32)
            ids = rgb[:, :, 0] + 256 * rgb[:, :, 1] + 65536 * rgb[:, :, 2]
            y, _ = labels(candidates, ids, annotations[stem]["segments_info"])
            zs.append(z)
            xs.append(x)
            ys.append(y)
        np.savez_compressed(
            dest / f"{part}.npz",
            Z=np.concatenate(zs),
            X=np.concatenate(xs),
            y=np.concatenate(ys),
        )


if __name__ == "__main__":
    main()
