"""3-D reconstruction of a serial-section stack: links chained to an anchor section, with the stack shape prior.

Every section k is placed by a map Psi_k from a regular grid over the anchor section (the volume's frame, in the anchor's
level-0 px) into section k's level-0 px. Chaining the links alone (prior=False) builds Psi_k link by link; small shape changes
that repeat from link to link then accumulate in sections far from the anchor. The stack shape prior bounds them: with
V_k = L_k^-1 (Psi_k - Psi^A_k) the non-affine part of section k's map in the anchor frame (Psi^A_k: the chain of the
pre-registrations, L_k its linear part) and Delta_k the increment that link k measures, it solves, on each side of the anchor,

    min_V  sum_k |V_k - V_{k-1} - Delta_k|^2  +  lam * sum_k |laplacian V_k|^2

in closed form (the first difference along z is diagonalised by its eigenvectors, the in-plane Laplacian with Neumann boundaries
by the DCT). Translations and affine trends have no curvature and pass almost unchanged; local accumulated deformation is damped.
lam = 100 on a 20 um grid as in the paper; on another grid it is rescaled to keep the same smoothing.

    links = MIMIR().register_stack(images, As)
    stack = reconstruct(images, links)                 # anchor in the middle, prior on
    vol = stack.volume(um_per_px=8)                    # [N, h, w, 3] uint8, sections aligned in the anchor frame
    stack.save("stack.npz")
"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.fft import dctn, idctn

from .io import Image, scaled
from .tissue import tissue_mask

LAM, GRID_UM = 100.0, 20.0


def affine_fit(P, Q):
    """least-squares 2x3 affine with Q ~ A [P, 1]."""
    coef, *_ = np.linalg.lstsq(np.c_[P, np.ones(len(P))], Q, rcond=None)
    return coef.T


def chain(links, grid, ka):
    """anchor-frame points grid [m, 2] -> [maps[k] = section k's level-0 px of every grid point] (link k: section k+1 -> k)."""
    maps = [None] * (len(links) + 1); maps[ka] = grid
    for k in range(ka - 1, -1, -1):
        maps[k] = links[k](maps[k + 1])
    for k in range(ka + 1, len(maps)):
        maps[k] = links[k - 1].inverse(maps[k - 1])
    return maps


def stack_prior(M, Aff, ka, lam, H, W):
    """M, Aff: chained full / affine-only maps (anchor grid [H*W, 2] -> section px) -> maps with the bending energy of every
    section's accumulated non-affine displacement penalised (weight lam, grid units)."""
    n = len(M); grid = Aff[ka]
    Lin = [affine_fit(grid, A)[:, :2] for A in Aff]
    Nt = [(M[k] - Aff[k]) @ np.linalg.inv(Lin[k]).T for k in range(n)]                     # non-affine displacement, anchor frame
    p, q = np.arange(H)[:, None], np.arange(W)[None]
    mu = 4 * np.sin(np.pi * p / (2 * H)) ** 2 + 4 * np.sin(np.pi * q / (2 * W)) ** 2         # Neumann Laplacian eigenvalues (DCT-II)
    out = [None] * n; out[ka] = M[ka]
    for side in (list(range(ka + 1, n)), list(range(ka - 1, -1, -1))):
        m = len(side)
        if m == 0:
            continue
        D = np.stack([Nt[side[i]] - (Nt[side[i - 1]] if i else Nt[ka]) for i in range(m)]).reshape(m, H, W, 2)
        Dm = np.eye(m) - np.eye(m, k=-1); nu, Vz = np.linalg.eigh(Dm.T @ Dm)
        B = np.einsum("ij,jhwc->ihwc", Vz.T @ Dm.T, D)                                       # z-modes of D^T Delta
        Bh = dctn(B, type=2, axes=(1, 2), norm="ortho")
        Xh = Bh / (nu[:, None, None, None] + lam * (mu ** 2)[None, :, :, None])
        X = np.einsum("ij,jhwc->ihwc", Vz, idctn(Xh, type=2, axes=(1, 2), norm="ortho")).reshape(m, H * W, 2)
        for i, k in enumerate(side):
            out[k] = Aff[k] + X[i] @ Lin[k].T
    return out


def anchor_grid(img, grid_um=GRID_UM, margin_um=1000.0):
    """regular grid over img's tissue bounding box plus a margin -> (origin [2] level-0 px, spacing px, H, W)."""
    th, W0, H0 = img.thumb(); m = tissue_mask(th); s = th.shape[1] / W0
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        x0, y0, x1, y1 = 0.0, 0.0, float(W0), float(H0)
    else:
        x0, y0, x1, y1 = xs.min() / s, ys.min() / s, (xs.max() + 1) / s, (ys.max() + 1) / s
    h = grid_um / img.um; pad = margin_um / img.um
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    return np.array([x0, y0]), h, int(np.ceil((y1 - y0) / h)) + 1, int(np.ceil((x1 - x0) / h)) + 1


class Stack:
    """the reconstructed stack: maps[k] [H, W, 2] = level-0 px of section k at each grid point of the anchor frame
    (grid point (i, j) is at origin + spacing * (j, i) in the anchor's level-0 px)."""

    def __init__(self, images, maps, origin, spacing, anchor, prior):
        self.images, self.origin, self.spacing, self.anchor, self.prior = images, np.asarray(origin, np.float64), float(spacing), anchor, prior
        self.maps = np.asarray(maps, np.float64)
        self.H, self.W = self.maps.shape[1:3]
        self._aff = {}

    def __len__(self):
        return len(self.maps)

    def grid_points(self):
        yy, xx = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing="ij")
        return np.stack([xx.ravel(), yy.ravel()], 1) * self.spacing + self.origin

    def _affine(self, k):
        if k not in self._aff:
            self._aff[k] = affine_fit(self.grid_points(), self.maps[k].reshape(-1, 2))
        return self._aff[k]

    def _sample(self, k, g):
        """exact bilinear sample of maps[k] at anchor-frame points g [n, 2]; outside the grid, the edge value continued by
        the section's affine fit."""
        from scipy.ndimage import map_coordinates
        u = (np.asarray(g, np.float64) - self.origin) / self.spacing
        uc = np.clip(u, 0, [self.W - 1, self.H - 1])
        v = np.stack([map_coordinates(self.maps[k, ..., c], [uc[:, 1], uc[:, 0]], order=1, mode="nearest") for c in (0, 1)], 1)
        return v + ((u - uc) * self.spacing) @ self._affine(k)[:, :2].T

    def to_section(self, k, g):
        """anchor-frame points (level-0 px of the anchor) -> level-0 px of section k."""
        return self._sample(k, g)

    def from_section(self, k, p, iters=12):
        """level-0 px of section k -> anchor-frame points (inverse of to_section, fixed-point iteration from the affine fit)."""
        p = np.asarray(p, np.float64)
        A = self._affine(k); Li = np.linalg.inv(A[:, :2])
        g = (p - A[:, 2]) @ Li.T
        for _ in range(iters):
            g = g + (p - self._sample(k, g)) @ Li.T
        return g

    def volume(self, um_per_px=8.0, alpha=False, background=255):
        """the aligned stack as [N, h, w, 3] uint8 (4 channels with alpha = tissue mask) at um_per_px in the anchor frame."""
        um = self.images[self.anchor].um
        r = um_per_px / um / self.spacing                                     # grid cells per output pixel
        h, w = int(np.floor((self.H - 1) / r)) + 1, int(np.floor((self.W - 1) / r)) + 1
        uy, ux = np.meshgrid(np.arange(h, dtype=np.float32) * r, np.arange(w, dtype=np.float32) * r, indexing="ij")
        V = np.zeros((len(self), h, w, 4 if alpha else 3), np.uint8)
        for k, img in enumerate(self.images):
            rgb, W0, _ = scaled(img, um_per_px=um_per_px * img.um / um)
            s = rgb.shape[1] / W0
            qx = cv2.remap(self.maps[k, ..., 0].astype(np.float32), ux, uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * s
            qy = cv2.remap(self.maps[k, ..., 1].astype(np.float32), ux, uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * s
            V[k, ..., :3] = cv2.remap(rgb, qx, qy, cv2.INTER_LINEAR, borderValue=(background,) * 3)
            if alpha:
                V[k, ..., 3] = cv2.remap(tissue_mask(rgb).astype(np.uint8) * 255, qx, qy, cv2.INTER_NEAREST, borderValue=0)
        return V

    def save(self, path):
        np.savez_compressed(str(path), maps=self.maps.astype(np.float32), origin=self.origin, spacing=self.spacing, anchor=self.anchor,
                            prior=self.prior, images=json.dumps([dict(path=str(i.path), um_per_px=i.um, key=i.key) for i in self.images]))

    @classmethod
    def load(cls, path):
        z = np.load(str(path))
        imgs = [Image(d["path"], d["um_per_px"], key=d["key"]) for d in json.loads(str(z["images"]))]
        return cls(imgs, z["maps"], z["origin"], float(z["spacing"]), int(z["anchor"]), bool(z["prior"]))


def reconstruct(images, links, anchor=None, prior=True, lam=LAM, grid_um=GRID_UM, margin_um=1000.0):
    """images: the N sections; links: N - 1 Transforms (link k: section k+1 -> k, as MIMIR.register_stack returns)
    -> Stack. anchor: index of the anchor section (default the middle one). lam: stack prior weight at a 20 um grid."""
    n = len(images)
    if len(links) != n - 1:
        raise ValueError(f"{n} images need {n - 1} links, got {len(links)}")
    ka = n // 2 if anchor is None else int(anchor)
    origin, h, H, W = anchor_grid(images[ka], grid_um, margin_um)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    grid = np.stack([xx.ravel(), yy.ravel()], 1) * h + origin
    M = chain(links, grid, ka)
    if prior and n > 1:
        Aff = chain([T.affine_only() for T in links], grid, ka)
        M = stack_prior(M, Aff, ka, lam * (GRID_UM / grid_um) ** 4, H, W)
    return Stack(images, np.stack(M).reshape(n, H, W, 2), origin, h, ka, prior)


def save_volume(path, V, um_per_px, section_um=None):
    """write a volume from Stack.volume as a multi-page TIFF (ImageJ hyperstack, pixel size in um)."""
    import tifffile
    meta = dict(unit="um", axes="ZYXS" if V.ndim == 4 else "ZYX")
    if section_um:
        meta["spacing"] = section_um
    tifffile.imwrite(str(path), V, imagej=True, resolution=(1 / um_per_px, 1 / um_per_px), metadata=meta, photometric="rgb")
