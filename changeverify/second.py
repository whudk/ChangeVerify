"""Score independently generated 6-bit membership rasters on the 593-pair SECOND roster."""

import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
from .__main__ import PALETTE
from .metrics import bootstrap, counts

ROSTER_SHA256 = "052c9464dbd63cc60f8f0de820c61b3daba57f6ca95c058583a3e3e9c757151d"
CLASSES = ("water", "ground", "low vegetation", "tree", "building", "playground")
FIELDS = ("precision", "recall", "IoU", "F1")


def roster(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != ROSTER_SHA256:
        raise ValueError(
            "Expected the original OpenDPR SECOND_val_593.txt bytes. Check line endings."
        )
    names = [x.strip() for x in data.decode("utf-8-sig").splitlines() if x.strip()]
    if (
        len(set(names)) != 593
        or len(names) != 593
        or any(n != Path(n).name or not n.endswith(".png") for n in names)
    ):
        raise ValueError("Unexpected SECOND roster")
    return names


def decode(path):
    with Image.open(path) as image:
        if image.mode == "L":
            return np.asarray(image)
        a = np.asarray(image.convert("RGB"))
    ids = np.full(a.shape[:2], 255, np.uint8)
    packed = (a[..., 0].astype(np.int32) << 16) | (a[..., 1].astype(np.int32) << 8) | a[..., 2]
    for i, (r, g, b) in enumerate(PALETTE):
        ids[packed == ((int(r) << 16) | (int(g) << 8) | int(b))] = i
    return ids


def reference(root, name):
    a, b = [decode(root / f"label{i}" / name) for i in (1, 2)]
    if (
        a.shape != b.shape
        or a.shape != (512, 512)
        or max(a.max(), b.max()) > 6
        or np.any((a > 0) != (b > 0))
    ):
        raise ValueError(f"Expected paired SECOND labels for {name}")
    return np.stack([a, b])


def pair_scores(path, gt):
    with Image.open(path) as image:
        p = np.asarray(image)
    if p.shape != gt.shape[1:] or p.dtype != np.uint8 or p.max() > 63:
        raise ValueError(f"Invalid packed prediction {path}")
    ids = np.arange(6, dtype=np.uint8)[:, None, None]
    pred = (p & (1 << ids)) != 0
    return counts(pred, (gt[0] == ids + 1) | (gt[1] == ids + 1))


def membership_metrics(total):
    """OpenDPR uses a stabilizer in both the ratios and the harmonic mean."""
    tp, fp, fn = np.moveaxis(np.asarray(total, dtype=float), -1, 0)
    eps = 1e-7
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    return np.stack(
        [100 * p, 100 * r, 100 * tp / (tp + fp + fn + eps), 200 * p * r / (p + r + eps)], -1
    )


def report(rows):
    def statistic(total):
        a = membership_metrics(total)
        return np.concatenate([a, a.mean(-2, keepdims=True)], -2)

    values = bootstrap(rows, statistic)
    return {
        "pairs": len(rows),
        "fields": "estimate, 2.5th and 97.5th percentiles (%)",
        "draws": 10000,
        "seed": 763315,
        "classwise": {
            k: dict(zip(FIELDS, v.tolist()))
            for k, v in zip((*CLASSES, "macro"), values, strict=True)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, required=True, help="SECOND directory with label1 and label2"
    )
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument(
        "--pred",
        type=Path,
        required=True,
        help="Predicted 6-bit grayscale PNGs named as in the roster",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new JSON output file.")
    names = roster(a.roster)
    rows = np.array([pair_scores(a.pred / n, reference(a.root, n)) for n in names])
    info = report(rows)
    info["roster_sha256"] = ROSTER_SHA256
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(info, f, indent=2, allow_nan=False)
    print(json.dumps(info["classwise"]["macro"], indent=2))


if __name__ == "__main__":
    main()
