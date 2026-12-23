"""Public ANHIR pairs, following the challenge's per-image diagonal convention."""
import csv
import numpy as np
from scipy.stats import wilcoxon
from mimir import Image, Transform, preregister

# original um/px per tissue set (ANHIR data page); dataset_medium images are downscaled by their folder's scale-XXpc.
# mammary gland: 2.294 um/px is the pixel size of the 25 % images (at 100 % the section would be 82 mm long) -> 0.5735 at 100 %
UM_ORIG = {
    "lung-lesion": 0.174,
    "lung-lobes": 1.274,
    "mammary-gland": 2.294 / 4,
    "mice-kidney": 0.227,
    "COAD": 0.468,
    "gastric": 0.2528,
    "breast": 0.2528,
    "kidney": 0.2528,
}


def tissue_set(rel):
    return rel.split("/")[0].rsplit("_", 1)[0]


def um_per_px(rel):
    return UM_ORIG[tissue_set(rel)] / (
        int(rel.split("/")[1].replace("scale-", "").replace("pc", "")) / 100.0
    )


def metrics(tre, diag, init):
    med = np.array([np.median(t / d) for t, d in zip(tre, diag)])
    mx = np.array([np.max(t / d) for t, d in zip(tre, diag)])
    rob = np.array([np.mean(t < i) for t, i in zip(tre, init)])
    return dict(
        MMrTRE=float(np.median(med)),
        AMrTRE=float(med.mean()),
        AMxrTRE=float(mx.mean()),
        robustness=float(rob.mean()),
        n_pairs=len(med),
    )


def points(path):
    with path.open() as f:
        return np.array([[float(r["X"]), float(r["Y"])] for r in csv.DictReader(f)])


def public(root):
    with (root / "dataset_medium.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "training"]
    if len(rows) != 230:
        raise ValueError(f"Expected 230 public pairs, found {len(rows)}")
    return rows


def pair_name(r):
    return (
        r["Source image"].replace("/", "__").removesuffix(".jpg")
        + "__TO__"
        + r["Target image"].split("/")[-1].removesuffix(".jpg")
    )


def evaluate(root, out, model, symmetric):
    rows = public(root)
    reg = None
    errors = {"initial": [], "affine": [], "mimir": []}
    diag = []
    for r in rows:
        path = out / (pair_name(r) + ".npz")
        src = points(root / r["Source landmarks"])
        tgt = points(root / r["Target landmarks"])
        if not path.exists():
            if reg is None:
                reg = model()

            def image(rel):
                return Image(root / rel, um_per_px(rel), key=rel.replace("/", "__"))

            fixed = image(r["Target image"])
            moving = image(r["Source image"])
            T, _ = reg.register(
                fixed, moving, preregister(fixed, moving)["A"], symmetric=symmetric
            )
            tmp = path.with_suffix(".part.npz")
            T.save(tmp)
            tmp.replace(path)
            print(path.name, flush=True)
        else:
            T = Transform.load(path)
        n = min(len(src), len(tgt))
        for key, p in [
            ("initial", src),
            ("affine", T.affine_only()(src)),
            ("mimir", T(src)),
        ]:
            errors[key].append(np.linalg.norm(p[:n] - tgt[:n], axis=1))
        diag.append(float(r["Image diagonal [pixels]"]))

    def report(indices):
        return {
            key: metrics(
                [e[i] for i in indices],
                [diag[i] for i in indices],
                [errors["initial"][i] for i in indices],
            )
            for key, e in errors.items()
        }

    sets = [tissue_set(r["Source image"]) for r in rows]
    med = {
        k: np.array([np.median(t / d) for t, d in zip(e, diag)])
        for k, e in errors.items()
    }
    m, a = med["mimir"], med["affine"]
    return dict(
        overall=report(range(len(rows))),
        per_set={
            s: report([i for i, v in enumerate(sets) if v == s])
            for s in sorted(set(sets))
        },
        better=int((m < a).sum()),
        worse=int((m > a).sum()),
        wilcoxon_p=float(wilcoxon(m, a).pvalue),
        pair_medians=dict(zip(map(pair_name, rows), m.tolist())),
    )
