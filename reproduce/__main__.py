"""Reproduce the public benchmarks with a released checkpoint."""
import argparse
import json
from pathlib import Path
import cv2
import torch
from mimir import MIMIR
from . import anhir, stacks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["prostate", "liver", "crc1", "anhir"])
    p.add_argument(
        "root", type=Path, help="Dataset directory (see reproduce/README.md)"
    )
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Separate results directory for each experiment",
    )
    p.add_argument("--model", default="mimir_stable")
    p.add_argument("--uni")
    p.add_argument("--tokens", type=Path, help="Optional on-disk token cache")
    p.add_argument(
        "--valis", type=Path, help="Optional stack maps from reproduce.valis_maps"
    )
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--one-way", action="store_true")
    modes.add_argument("--global-only", action="store_true")
    a = p.parse_args()
    if a.dataset == "anhir" and a.valis:
        p.error("--valis is for stacks only")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    out = a.out / a.dataset
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(
        model=a.model,
        one_way=a.one_way,
        global_only=a.global_only,
        root=str(a.root.resolve()),
        uni=a.uni,
    )
    config = out / "run.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        p.error("Existing run differs. Use a fresh --out directory.")
    config.write_text(json.dumps(spec, indent=2))

    def model():
        return MIMIR(
            model=a.model,
            uni=a.uni,
            win_tiles=0 if a.global_only else 45,
            cache=a.tokens,
        )

    if a.dataset == "anhir":
        results = anhir.evaluate(a.root, out, model, not a.one_way)
        print(results["overall"])
    else:
        ids, imgs = stacks.images(a.root, a.dataset, out / "thumbs")
        links = stacks.register(ids, imgs, out, model, not a.one_way)
        results = stacks.evaluate(a.root, a.dataset, ids, imgs, links, a.valis)
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
