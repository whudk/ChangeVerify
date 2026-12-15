"""Recreate the spatial and temporal controls on a local SECOND split."""

import argparse
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
from .pipeline import ChangeVerify
from .second import reference, roster
from .__main__ import rgb, native
from .metrics import bootstrap, metrics, ordered_counts, agreement_counts

OFFSETS = (0, 2, 4, 8, 12, 16, 24, 32)
ARMS = ("Gated XOR", "CPV only", "SHC only", "CPV + SHC")
AXES = ((1, 0), (0, 1), (-1, 0), (0, -1))


def shift_plan(names):
    ids = sorted(
        names, key=lambda s: hashlib.sha256(("cv-shift-pre-v1/" + s).encode()).digest()
    )
    return [(n, AXES[i % 4]) for i, n in enumerate(ids[:16])]


def xor_labels(e):
    v = np.rint(np.clip(e.votes, 0, 1) * 255).astype(np.float32) / 255
    top = (0.72 * v.min(0) + 0.28 * v.max(0)).argmax(1).astype("uint8") + 1
    return top * ((top[0] != top[1]) & e.gate)


def displaced(model, source, axis):
    dx, dy = axis
    rows = []
    for d in OFFSETS:
        shifted = cv2.warpAffine(
            source,
            np.float32([[1, 0, dx * d], [0, 1, dy * d]]),
            (512, 512),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        e = model.encode(source, shifted)
        masks = [xor_labels(e)[0] > 0]
        for switch in (False, True):
            masks.append(e.verify(cpv=switch, decoder=model.sam).mask())
        rows.append([int(m[16:-16, 16:-16].sum()) for m in masks])
        del e
    return np.array(rows)


def shift_result(rows):
    def stat(total):
        a = total * 100 / (len(rows) * 224**2)
        return np.concatenate((a, a[..., 2:3] - a[..., 1:2]), -1)

    x = bootstrap(rows, stat)
    return {
        d: dict(zip(("gated_xor", "cpv_off", "cpv_on", "cpv_effect_pp"), v.tolist()))
        for d, v in zip(OFFSETS, x)
    }


def reverse_predictions(e):
    def compute(ev):
        pred = [xor_labels(ev)]
        pred.extend(
            ev.verify(cpv=a, shc=b).labels
            for a, b in [(True, False), (False, True), (True, True)]
        )
        return np.stack(pred).repeat(2, -1).repeat(2, -2)

    return compute(e), compute(e.reversed())


def reverse_counts(forward, swapped, gt):
    return np.array(
        [
            np.concatenate(
                [ordered_counts(f, gt), ordered_counts(s, gt[::-1]), agreement_counts(f, s)]
            )
            for f, s in zip(forward, swapped, strict=True)
        ]
    )


def reverse_result(rows):
    def stat(t):
        original = metrics(t[..., :3])[..., 3]
        reversed_f1 = metrics(t[..., 3:6])[..., 3]
        agreement = 100 * t[..., 6] / np.maximum(t[..., 7], 1)
        return np.stack([original, reversed_f1, agreement], axis=-1)

    table = bootstrap(rows, stat)
    delta = bootstrap(rows, lambda t: metrics(t[:, 3, :3]) - metrics(t[:, 1, :3]))
    return {
        "arms": {
            k: dict(zip(("ordered_f1", "reversed_f1", "swap_agreement"), v.tolist()))
            for k, v in zip(ARMS, table)
        },
        "shc_given_cpv_pp": dict(zip(("precision", "recall", "iou", "f1"), delta.tolist())),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["shift", "reverse"])
    for key in ("weights", "root", "roster", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    names = roster(args.roster)
    if args.out.exists():
        p.error("Use a new output directory for each run.")
    plan = shift_plan(names) if args.study == "shift" else [(n, None) for n in names]
    model = ChangeVerify(args.weights)
    args.out.mkdir(parents=True)
    rows = []
    for i, (name, axis) in enumerate(plan, 1):
        im1 = rgb(args.root / "im1" / name)
        if axis is not None:
            item = displaced(model, im1, axis)
        else:
            predictions = reverse_predictions(model.encode(im1, rgb(args.root / "im2" / name)))
            item = reverse_counts(*predictions, reference(args.root, name))
        rows.append(item)
        np.save(args.out / (name + ".npy"), item, allow_pickle=False)
        print(i, len(plan), name, flush=True)
    result = (shift_result if args.study == "shift" else reverse_result)(np.array(rows))
    record = {
        "study": args.study,
        "pairs": len(rows),
        "units": "estimate, paired 95% lower, upper (% or pp)",
        "resamples": 10000,
        "seed": 763315,
        "results": result,
    }
    (args.out / "summary.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
