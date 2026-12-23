"""Command line.

  mimir register FIXED MOVING --out DIR          pair: transform.npz (moving -> fixed), prereg.json, preview PNGs
  mimir stack SLIDE [SLIDE ...] --out DIR        serial sections in order: links, stack.npz, volume.tif
  mimir apply transform.npz points.csv           map x,y points (level-0 px) moving -> fixed (--inverse: fixed -> moving)

Pixel sizes are read from the slides; pass --um-per-px for images without that metadata (all slides must share it).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def _common(ap):
    ap.add_argument("--um-per-px", type=float, default=None, help="pixel size of the images (default: read from the files)")
    ap.add_argument("--model", default="mimir_stable", help="released checkpoint name, folder or .safetensors file")
    ap.add_argument("--uni", default=None, help="local UNI pytorch_model.bin (default: download from the Hugging Face Hub)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache", default=None, help="folder for UNI tokens, reused by later runs")
    ap.add_argument("--out", required=True)


def _images(paths, um, out):
    from .io import Image
    return [Image(p, um, cache_dir=Path(out) / "thumbs") for p in paths]


def _jsonable(d):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def cmd_register(a):
    import cv2
    from . import MIMIR, preregister
    from .warp import overlay, warp_pair
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fixed, moving = _images([a.fixed, a.moving], a.um_per_px, out)
    t0 = time.time(); P = preregister(fixed, moving, device=a.device)
    json.dump(dict(A=P["A"].tolist(), A_rigid=P["A_rigid"].tolist(), A_similarity=P["A_sim"].tolist(), info=_jsonable(P["info"])),
              open(out / "prereg.json", "w"), indent=1)
    reg = MIMIR(a.model, uni=a.uni, device=a.device, cache=a.cache)
    T, info = reg.register(fixed, moving, P["A"], symmetric=not a.one_way)
    T.save(out / "transform.npz")
    print(f"registered in {time.time() - t0:.0f} s -> {out / 'transform.npz'}")
    if a.preview_um > 0:
        f, m = warp_pair(fixed, moving, T, a.preview_um)
        for name, im in (("fixed", f), ("moving_registered", m), ("overlay", overlay(f, m))):
            cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        print(f"previews at {a.preview_um:g} um/px -> {out}")


def cmd_stack(a):
    from . import MIMIR, preregister
    from .stack import reconstruct, save_volume
    from .transform import Transform
    out = Path(a.out); (out / "links").mkdir(parents=True, exist_ok=True)
    imgs = _images(a.slides, a.um_per_px, out)
    if len(imgs) < 2:
        sys.exit("a stack needs at least two sections")
    t0 = time.time(); As, pre = [], []
    for k in range(len(imgs) - 1):
        P = preregister(imgs[k], imgs[k + 1], device=a.device); As.append(P["A"])
        pre.append(dict(fixed=str(imgs[k].path), moving=str(imgs[k + 1].path), A=P["A"].tolist(), info=_jsonable(P["info"])))
    json.dump(pre, open(out / "prereg.json", "w"), indent=1)
    print(f"pre-registered {len(As)} links in {time.time() - t0:.0f} s")
    reg = MIMIR(a.model, uni=a.uni, device=a.device, cache=a.cache)
    log = lambda k, T, info: (T.save(out / "links" / f"link_{k:04d}.npz"),
                              print(f"link {k + 1}/{len(As)}: {info['seconds_embed'] + info['seconds_field']:.0f} s", flush=True))
    links = reg.register_stack(imgs, As, symmetric=not a.one_way, on_link=log)
    S = reconstruct(imgs, links, anchor=a.anchor, prior=not a.no_prior, lam=a.lam, grid_um=a.grid_um)
    S.save(out / "stack.npz")
    print(f"stack of {len(S)} sections, anchor {S.anchor}, prior {'on' if S.prior else 'off'} -> {out / 'stack.npz'}")
    if a.volume_um > 0:
        save_volume(out / "volume.tif", S.volume(a.volume_um), a.volume_um, a.section_um)
        print(f"volume at {a.volume_um:g} um/px -> {out / 'volume.tif'}")


def cmd_apply(a):
    from .transform import Transform
    T = Transform.load(a.transform)
    p = np.loadtxt(a.points, delimiter=",", ndmin=2, skiprows=1 if a.header else 0)[:, :2]
    q = T.inverse(p) if a.inverse else T(p)
    np.savetxt(a.output or sys.stdout, q, delimiter=",", fmt="%.3f", header="x,y", comments="")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mimir", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="register a moving slide onto a fixed slide")
    r.add_argument("fixed"); r.add_argument("moving"); _common(r)
    r.add_argument("--one-way", action="store_true", help="skip the symmetric (swapped-roles) pass")
    r.add_argument("--preview-um", type=float, default=8.0, help="pixel size of the preview PNGs (0: none)")
    r.set_defaults(fn=cmd_register)
    s = sub.add_parser("stack", help="register and reconstruct serial sections given in order")
    s.add_argument("slides", nargs="+"); _common(s)
    s.add_argument("--anchor", type=int, default=None, help="index of the anchor section (default: the middle one)")
    s.add_argument("--no-prior", action="store_true", help="plain chain of links, without the stack shape prior")
    s.add_argument("--lam", type=float, default=100.0, help="stack prior weight (at a 20 um grid)")
    s.add_argument("--grid-um", type=float, default=20.0, help="grid spacing of the reconstruction")
    s.add_argument("--one-way", action="store_true", help="skip the symmetric (swapped-roles) pass")
    s.add_argument("--volume-um", type=float, default=8.0, help="pixel size of volume.tif (0: no volume)")
    s.add_argument("--section-um", type=float, default=None, help="section spacing written into volume.tif")
    s.set_defaults(fn=cmd_stack)
    p = sub.add_parser("apply", help="map points through a saved pair transform")
    p.add_argument("transform"); p.add_argument("points", help="CSV with x,y in level-0 px")
    p.add_argument("--inverse", action="store_true"); p.add_argument("--header", action="store_true", help="the CSV has a header row")
    p.add_argument("--output", default=None)
    p.set_defaults(fn=cmd_apply)
    a = ap.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
