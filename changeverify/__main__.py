"""Run the shared verifier and save native-resolution categorical predictions."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .pipeline import ChangeVerify, DEFAULT_QUERIES, vocabulary
from .verification import CUTOFF

PALETTE = np.array(
    [
        [255, 255, 255],
        [0, 0, 255],
        [128, 128, 128],
        [0, 128, 0],
        [0, 255, 0],
        [128, 0, 0],
        [255, 0, 0],
    ],
    np.uint8,
)


def rgb(path):
    with Image.open(path) as f:
        if f.size != (512, 512):
            raise ValueError(f"Expected a 512 x 512 tile: {path}")
        return np.asarray(f.convert("RGB"))


def native(x):
    return x.repeat(2, axis=0).repeat(2, axis=1)


def export(out, pred, gate, config):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    first, last = map(native, pred.labels)
    Image.fromarray(np.uint8(native(pred.mask())) * 255).save(out / "change.png")
    Image.fromarray(np.uint8(native(gate)) * 255).save(out / "candidates.png")
    for name, arr in (("from", first), ("to", last)):
        Image.fromarray(arr).save(out / (name + ".png"))
        if pred.queries == DEFAULT_QUERIES:
            Image.fromarray(PALETTE[arr]).save(out / (name + "_rgb.png"))
    masks = np.stack([native(pred.mask(q)) for q in pred.queries])
    if pred.queries == DEFAULT_QUERIES:
        Image.fromarray(native((pred.packed[0] | pred.packed[1]).astype(np.uint8))).save(
            out / "packed.png"
        )
    for i, m in enumerate(masks, 1):
        Image.fromarray(np.uint8(m) * 255).save(out / f"query_{i:02d}.png")
    meta = {
        "class_ids": dict(enumerate(pred.queries, start=1)),
        "threshold": CUTOFF,
        **config,
        "caption": pred.describe(),
        "pixel_counts": dict(zip(pred.queries, masks.sum((1, 2)).tolist())),
    }
    (out / "result.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, required=True, help="A new directory for this prediction"
    )
    p.add_argument(
        "--queries",
        nargs="+",
        default=DEFAULT_QUERIES,
        help="Two to sixteen competing class names",
    )
    p.add_argument(
        "--low-memory",
        action="store_true",
        help="Encode dates separately and offload DINO between steps",
    )
    for stage in ("cpv", "shc", "ipr"):
        p.add_argument("--no-" + stage, action="store_true", help="Disable " + stage.upper())
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh --out directory to protect existing files.")
    q = vocabulary(args.queries)
    before, after = rgb(args.before), rgb(args.after)
    model = ChangeVerify(args.weights, low_memory=args.low_memory)
    evidence = model.encode(before, after, q)
    config = {
        "cpv": not args.no_cpv,
        "shc": not args.no_shc,
        "ipr_rounds": 0 if args.no_ipr else 3,
    }
    config["low_memory"] = args.low_memory
    pred = evidence.verify(
        cpv=config["cpv"],
        shc=config["shc"],
        decoder=None if args.no_ipr else model.sam,
        batch=1 if args.low_memory else 12,
    )
    meta = export(args.out, pred, evidence.gate, config)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
