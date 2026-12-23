"""Fit the category head on LaRS Train candidates."""

import argparse
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from airs_sam3.category import Head, metrics

SEED = 20260917
CATS = [11, 12, 13, 14, 15, 16, 17, 19]


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    fit(a.train, a.calibration, Path(a.output))


def load(path):
    with np.load(path, allow_pickle=False) as f:
        z, x, y = f["Z"], f["X"], f["y"]
    if z.shape != (len(y), 256) or x.shape != (len(y), 37):
        raise ValueError("Candidate array shape mismatch")
    if not np.isfinite(z).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    if np.any((y < -1) | (y > 8)):
        raise ValueError("Invalid supervision labels")
    keep = y >= 0
    return z[keep], x[keep], y[keep].astype(np.int64)


def fit(train, calibration, output):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainz, trainx, trainy = load(train)
    calz, calx, caly = load(calibration)
    mean = trainx.mean(0)
    std = trainx.std(0)
    std[std < 1e-6] = 1
    z = torch.tensor(trainz, device=device)
    x = torch.tensor((trainx - mean) / std, device=device)
    y = torch.tensor(trainy, device=device)
    cz = torch.tensor(calz, device=device)
    cx = torch.tensor((calx - mean) / std, device=device)
    counts = np.bincount(trainy, minlength=9)
    weights = np.zeros(9, np.float32)
    present = counts > 0
    weights[present] = np.minimum(np.sqrt(len(trainy) / (9 * counts[present])), 5)
    cw = torch.tensor(weights, device=device)
    net = Head().to(device)
    batch = 512
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    best = -1.0
    stale = 0
    dest = output
    dest.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, 101):
        net.train()
        order = torch.randperm(len(y), device=device)
        loss_sum = 0
        for start in range(0, len(y), batch):
            ix = order[start : start + batch]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(z[ix], x[ix]), y[ix], weight=cw)
            loss.backward()
            opt.step()
            loss_sum += float(loss) * len(ix)
        net.eval()
        with torch.no_grad():
            pred = (
                torch.cat(
                    [
                        net(cz[i : i + batch], cx[i : i + batch]).argmax(1)
                        for i in range(0, len(caly), batch)
                    ]
                )
                .cpu()
                .numpy()
            )
        m = metrics(caly, pred)
        improved = m["macro_F1"] > best
        if improved:
            best = m["macro_F1"]
            stale = 0
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                    "mean": mean,
                    "std": std,
                    "category_order": CATS + ["background"],
                    "epoch": epoch,
                },
                dest / "best.pt",
            )
        else:
            stale += 1
        print(
            f"Epoch {epoch}  loss {loss_sum / len(y):.4f}  macro-F1 {m['macro_F1']:.4f}",
            flush=True,
        )
        if stale >= 10:
            break


if __name__ == "__main__":
    main()
