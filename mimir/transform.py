"""A registration result: moving -> fixed map in level-0 px, the bounded affine followed by the MIMIR field.

Link: one direction (A: moving -> fixed, 2x3; field [2, G, G] over the fixed-frame global FOV, center/half; field None = affine
only). Transform: the forward link and, when symmetric, the backward link (fixed registered onto moving). A symmetric map
averages the forward map with the inverted backward one, which cancels any bias of the fixed/moving roles.
"""
import numpy as np
import torch

from .fields import field_at


def _apply(A, x):
    return x @ A[:2, :2].T + A[:2, 2]


def _inv(A):
    return np.linalg.inv(np.vstack([A, [0, 0, 1]]))[:2]


class Link:
    def __init__(self, A, field=None, center=None, half=None):
        self.A = np.asarray(A, np.float64)
        self.field = None if field is None else torch.as_tensor(field).float()
        self.center = None if center is None else np.asarray(center, np.float64)
        self.half = None if half is None else float(half)

    def forward(self, x):                                     # moving -> fixed
        y = _apply(self.A, x)
        if self.field is None:
            return y
        c = (y - self.center) / self.half
        return (c + field_at(self.field, c).numpy()) * self.half + self.center

    def inverse(self, q, iters=5):                            # fixed -> moving (fixed-point inversion of the field)
        if self.field is not None:
            p = (q - self.center) / self.half; s = p.copy()
            for _ in range(iters + 1):
                s = p - field_at(self.field, s).numpy()
            q = s * self.half + self.center
        return _apply(_inv(self.A), q)

    def state(self):
        return dict(A=self.A, field=self.field, center=self.center, half=self.half)


class Transform:
    """moving -> fixed. __call__ maps moving points (level-0 px, [n, 2]) into the fixed image, inverse() the other way."""

    def __init__(self, fwd, rev=None):
        self.fwd, self.rev = fwd, rev

    @property
    def symmetric(self):
        return self.rev is not None

    def __call__(self, x):
        x = np.asarray(x, np.float64)
        return 0.5 * (self.fwd.forward(x) + self.rev.inverse(x)) if self.rev is not None else self.fwd.forward(x)

    def inverse(self, x):
        x = np.asarray(x, np.float64)
        return 0.5 * (self.fwd.inverse(x) + self.rev.forward(x)) if self.rev is not None else self.fwd.inverse(x)

    def save(self, path):
        """plain arrays in an .npz (no pickle): A, field, center, half per direction."""
        out = {}
        for tag, L in (("fwd", self.fwd), ("rev", self.rev)):
            if L is None:
                continue
            out[f"{tag}_A"] = L.A
            if L.field is not None:
                out[f"{tag}_field"] = L.field.numpy(); out[f"{tag}_center"] = L.center; out[f"{tag}_half"] = np.array(L.half)
        np.savez_compressed(str(path), **out)

    @classmethod
    def load(cls, path):
        z = np.load(str(path))
        link = lambda t: None if f"{t}_A" not in z else Link(z[f"{t}_A"], *((z[f"{t}_field"], z[f"{t}_center"], float(z[f"{t}_half"]))
                                                                             if f"{t}_field" in z else ()))
        return cls(link("fwd"), link("rev"))

    def one_way(self):
        return Transform(self.fwd)

    def affine_only(self):
        return Transform(Link(self.fwd.A))
