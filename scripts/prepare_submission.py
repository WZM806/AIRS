"""Validate LaRS RGB panoptic predictions and package flat PNG archives."""

import argparse
from pathlib import Path
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True)
    p.add_argument("--image-list", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--track", choices=["panoptic", "semantic"], default="panoptic")
    a = p.parse_args()
    import numpy as np
    from PIL import Image

    names = [
        Path(x.strip()).stem + ".png"
        for x in Path(a.image_list).read_text().splitlines()
        if x.strip()
    ]
    if len(names) != 1203:
        raise ValueError("Expected all 1,203 LaRS Test images")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate names")
    root = Path(a.predictions)
    if {x.name for x in root.glob("*.png")} != set(names):
        raise ValueError("Prediction list mismatch")
    for name in names:
        im = Image.open(root / name)
        arr = np.asarray(im)
        if im.mode != "RGB" or arr.dtype != np.uint8:
            raise ValueError("Expected RGB uint8 PNG")
        if a.track == "panoptic":
            ids = set(np.unique(arr[:, :, 0]).tolist())
            if not ids <= {0, 1, 3, 5, 11, 12, 13, 14, 15, 16, 17, 19}:
                raise ValueError("Illegal class IDs")
            inst = arr[:, :, 1].astype(np.uint16) * 256 + arr[:, :, 2]
            thing = np.isin(arr[:, :, 0], [11, 12, 13, 14, 15, 16, 17, 19])
            if np.any(inst[thing] == 0) or np.any(inst[~thing] != 0):
                raise ValueError("Invalid instance encoding")
            for value in np.unique(inst[thing]):
                if len(np.unique(arr[:, :, 0][inst == value])) != 1:
                    raise ValueError("Instance spans classes")
        elif not set(map(tuple, arr.reshape(-1, 3))) <= {
            (247, 195, 37),
            (41, 167, 224),
            (90, 75, 164),
        }:
            raise ValueError("Invalid semantic colors")
    with zipfile.ZipFile(a.output, "x", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(names):
            z.write(root / name, name)
    print("PASS")


if __name__ == "__main__":
    main()
