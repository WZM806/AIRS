"""Recover the exact fitting order using a local, officially obtained LaRS Train set."""
import hashlib
import json
from pathlib import Path


def train_split(official):
    path = Path(__file__).resolve().parents[1] / "configs/calibration_split.json"
    split = json.loads(path.read_text())
    names = sorted(row["file_name"] for row in official["images"])
    if hashlib.sha256("\n".join(names).encode()).hexdigest() != split["sorted_names_sha256"]:
        raise ValueError("Expected LaRS v1.0.0 Train filenames")
    indices = set(split["calibration_indices"])
    if len(indices) != 520 or not indices.issubset(range(len(names))):
        raise ValueError("Invalid calibration indices")
    return [
        {"file_name": name, "partition": group}
        for group in ("train", "calibration")
        for i, name in enumerate(names)
        if (i in indices) == (group == "calibration")
    ]
