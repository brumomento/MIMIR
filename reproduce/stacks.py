from pathlib import Path
import numpy as np
from mimir import Image, Transform, preregister
from mimir.stack import chain, stack_prior
from .grids import grid_for
from .metrics import landmarks, masks, fidelity, tissue_support
from .crc import correlations

CRC_IDS = "001 006 013 019 024 028 033 038 043 048 053 058 063 068 073 077 083 085 090 096 101 105".split()


def images(root, organ, cache):
    ids = (
        CRC_IDS
        if organ == "crc1"
        else [f"{i:03}" for i in range(1, 261 if organ == "prostate" else 48)]
    )
    imgs = []
    for s in ids:
        if organ == "crc1":
            f = root / f"WD-76845-{s}.ome.tif"
            key = f"crc1_{s}"
        else:
            f = root / organ / f"{s}.tif"
            key = f"kart_{organ}_{s}"
        if not f.is_file():
            raise FileNotFoundError(f)
        imgs.append(
            Image(f, 0.325 if organ == "crc1" else 0.46, key=key, cache_dir=cache)
        )
    return ids, imgs


def register(ids, imgs, out, model, symmetric):
    files = [out / f"{a}_{b}.npz" for a, b in zip(ids, ids[1:])]
    k = next((i for i, f in enumerate(files) if not f.exists()), len(files))
    if k < len(files):
        reg = model()
        As = [preregister(a, b)["A"] for a, b in zip(imgs[k:], imgs[k + 1 :])]

        def save(i, T, info):
            tmp = files[k + i].with_suffix(".part.npz")
            T.save(tmp)
            tmp.replace(files[k + i])
            print(files[k + i].name, flush=True)

        reg.register_stack(imgs[k:], As, symmetric=symmetric, on_link=save)
    return [Transform.load(f) for f in files]


def evaluate(root, organ, ids, imgs, links, valis=None):
    g, H, W, h, anchor = grid_for(organ)
    k = ids.index(anchor)
    aff = [t.affine_only() for t in links]
    a = chain(aff, g, k)
    m = chain(links, g, k)
    results = {}
    support = tissue_support(imgs)

    def score(key, v, grid, H, W, h, ts, base):
        print("Scoring", organ, key, flush=True)
        r = fidelity(v, grid, masks(support, v), H, W, h, k, imgs[0].um)
        if organ == "crc1":
            r.update(correlations(imgs, ts, grid, H, W, h, k, v, base))
        else:
            r.update(landmarks(root, organ, ids, v, grid))
        results[key] = r
        print(key, r["aniso"], r.get("ncc_median", r.get("ATRE1")), flush=True)

    if organ == "crc1":
        identity = [g] * len(ids)
        results["unregistered"] = correlations(
            imgs, None, g, H, W, h, k, identity, identity
        )
    score("affine", a, g, H, W, h, aff, a)
    score("plain", m, g, H, W, h, links, m)
    score("prior", stack_prior(m, a, k, 100, H, W), g, H, W, h, links, m)
    if valis:
        grid, H, W, h, _ = grid_for(organ, padded=False)
        with np.load(valis) as v:
            vm = [v[s + "_nonrigid"].astype(float) for s in ids]
        score("valis", vm, grid, H, W, h, None, [grid] * len(ids))
    return results
