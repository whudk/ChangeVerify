"""Run the shared six-query core on a complete, fixed SECOND roster."""

import argparse
import json
from pathlib import Path
from PIL import Image
from .pipeline import ChangeVerify
from .second import roster, ROSTER_SHA256
from .__main__ import native, rgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "roster", "weights", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--low-memory", action="store_true")
    p.add_argument("--no-ipr", action="store_true")
    args = p.parse_args()
    names = roster(args.roster)
    for n in names:
        for d in ("im1", "im2"):
            f = args.root / d / n
            if not f.is_file():
                raise FileNotFoundError(f)
    if args.out.exists():
        p.error("Choose a fresh directory for this run.")
    model = ChangeVerify(args.weights, low_memory=args.low_memory)
    args.out.mkdir(parents=True)
    opts = {
        "roster_sha256": ROSTER_SHA256,
        "low_memory": args.low_memory,
        "ipr": not args.no_ipr,
        "readout": "shared six-query core",
    }
    (args.out / "settings.json").write_text(json.dumps(opts, indent=2), encoding="utf8")
    for i, n in enumerate(names, 1):
        pred = model.predict(
            rgb(args.root / "im1" / n), rgb(args.root / "im2" / n), ipr=not args.no_ipr
        )
        packed = native((pred.packed[0] | pred.packed[1]).astype("uint8"))
        Image.fromarray(packed).save(args.out / n)
        print(f"{i}/{len(names)} {n}", flush=True)


if __name__ == "__main__":
    main()
