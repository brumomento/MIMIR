"""Landmark accuracy and local deformation on section-to-volume maps."""
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from mimir.stack import affine_fit
from mimir.tissue import tissue_mask

MPP = 0.46
Z_UM = 5.0


def stats(x):
    x = np.asarray(x, np.float64)
    return dict(
        mean=float(x.mean()),
        max=float(x.max()),
        sd=float(x.std()),
        median=float(np.median(x)),
        n=int(len(x)),
    )


def line_dev(T):
    z = np.arange(len(T)) * Z_UM
    A = np.c_[np.ones_like(z), z]
    coef, *_ = np.linalg.lstsq(A, T, rcond=None)
    return np.linalg.norm(T - A @ coef, axis=1)


def jac(M, H, W, h):
    G = M.reshape(H, W, 2)
    return np.stack([np.gradient(G, h, axis=1), np.gradient(G, h, axis=0)], -1).reshape(
        -1, 2, 2
    )


def anisotropy(j):
    """Singular value ratio of 2x2 matrices via the two planar stretch modes."""
    a, b, c, d = j.reshape(-1, 4).T
    u = np.hypot(a + d, b - c)
    v = np.hypot(a - d, b + c)
    return (u + v) / np.abs(u - v)


def fidelity(maps, grid, masks, H, W, h, ka, mpp=MPP):
    per, links = [], []
    previous = None
    for k, (M, m) in enumerate(zip(maps, masks)):
        J = jac(M, H, W, h)
        if k != ka and m.sum() >= 50:
            A = affine_fit(grid[m], M[m])
            r = M[m] - (grid[m] @ A[:, :2].T + A[:, 2])
            shape = anisotropy(np.linalg.inv(A[:, :2]) @ J[m])
            per.append(
                dict(
                    dist=abs(k - ka),
                    nonrigid_um=float(np.sqrt((r**2).sum(1).mean()) * mpp),
                    aniso=float(np.median(shape)),
                    folds=float(100 * (np.linalg.det(J[m]) <= 0).mean()),
                )
            )
        if previous is not None:
            common = masks[k - 1] & m
            if common.sum() >= 50:
                A = affine_fit(maps[k - 1][common], M[common])
                # The determinant factor in the inverse cancels in the ratio.
                adj = previous[common, ::-1, ::-1].transpose(0, 2, 1) * np.array(
                    [[1, -1], [-1, 1]]
                )
                ratio = anisotropy(np.linalg.inv(A[:, :2]) @ (J[common] @ adj))
                links.append(float(np.median(ratio)))
        previous = J
    S = dict(
        nonrigid_um=float(np.median([p["nonrigid_um"] for p in per])),
        aniso=float(np.median([p["aniso"] for p in per])),
        folds_max=float(max(p["folds"] for p in per)),
        link_aniso=float(np.median(links)),
    )
    for lo, hi in ((1, 10), (11, 60), (61, 1000)):
        sel = [p["aniso"] for p in per if lo <= p["dist"] <= hi]
        if sel:
            S[f"aniso_d{lo}-{hi}"] = float(np.median(sel))
    return S


def tissue_support(images):
    support = []
    for im in images:
        thumb, w, _ = im.thumb()
        support.append((tissue_mask(thumb), thumb.shape[1] / w))
    return support


def masks(support, maps):
    out = []
    for (mask, scale), m in zip(support, maps):
        x, y = (m * scale).astype(int).T
        out.append(mask[y.clip(0, mask.shape[0] - 1), x.clip(0, mask.shape[1] - 1)])
    return out


def inverse_points(mapped, grid, points):
    """Piecewise linear inverse. Use a local Delaunay triangulation only if
    every triangle's circumdisk lies inside the queried neighbourhood."""
    tree = cKDTree(mapped)
    result = []
    for p in points:
        dist, idx = tree.query(p, k=min(48, len(mapped)))
        local = LinearNDInterpolator(mapped[idx], grid[idx])
        i = local.tri.find_simplex(p)
        if i >= 0:
            a, b, c = mapped[idx[local.tri.simplices[i]]]
            edges = np.stack((b - a, c - a))
            r = np.linalg.solve(2 * edges, (edges**2).sum(1))
            if np.linalg.norm(r) + np.linalg.norm(a + r - p) < dist[-1]:
                result.append(local(p)[0])
                continue
        result.append(LinearNDInterpolator(mapped, grid)(p)[0])
    return np.array(result)


def landmarks(root, organ, sections, maps, grid):
    f = root / f"fiducialcoordinates_{organ}_observer1.txt"
    coords = {}
    for line in f.read_text().splitlines()[1:]:
        key, *values = line.split("\t")
        coords[key.split(".")[0]] = np.array(
            [float(v) for v in values if v.strip()]
        ).reshape(-1, 2)[:, ::-1]
    if organ == "liver":
        t = (
            np.stack(
                [inverse_points(m, grid, coords[s]) for m, s in zip(maps, sections)]
            )
            * MPP
        )
        d = np.linalg.norm(np.diff(t, axis=0), axis=-1)
        full = np.isfinite(t).all((0, 2))
        return dict(
            n_common=int(np.isfinite(t).all(-1).sum()),
            TRE1=stats(d[np.isfinite(d)]),
            ATRE1=stats(
                np.concatenate([line_dev(t[:, j]) for j in np.flatnonzero(full)])
            ),
        )
    pairs = np.stack([coords[s] for s in sections[:-1]])
    shifts = []
    for i, m in enumerate(maps):
        q = np.concatenate(
            ([pairs[i - 1, 4:]] if i else [])
            + ([pairs[i, :4]] if i < len(pairs) else [])
        )
        p = inverse_points(m, grid, q) * MPP
        if i:
            shifts.append(last - p[:4])
        last = p[-4:]
    d = np.array(shifts)
    valid = np.isfinite(d).all(-1)

    def score(sel):
        steps = [row[mask].mean(0) for row, mask in zip(d, sel) if mask.any()]
        return dict(
            n_common=int(sel.sum()),
            TRE1=stats(np.linalg.norm(d[sel], axis=1)),
            ATRE1=stats(np.linalg.norm(np.cumsum(steps, axis=0), axis=1)),
        )

    # Zero-based landmark indices outside the original VALIS map support.
    common = valid.copy()
    for section, j in [("004", 3), ("036", 3), ("037", 3), ("041", 2), ("042", 2)]:
        common[sections.index(section), j] = False
    return dict(**score(valid), shared=score(common))
