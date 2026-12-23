"""MIMIR registration of a pair or of a serial stack.

  pre-registration   NGF bounded affine on thumbnails (mimir.prereg), moving -> fixed
  tiles              114 um tiles on the fixed image's tissue (mask on its 2048-px thumbnail)
  tokens             UNI quadrant tokens of the fixed tiles, and of the moving image read through the pre-registration onto the
                     same tiles; only tiles some field of view reads are embedded
  field              global pass + 5 mm windows (mimir.fields.predict_field)
  symmetric          the same with the roles swapped (moving tiles; fixed read through the inverse affine); the two maps are
                     averaged (mimir.transform.Transform)
In a stack every section is embedded once on its own tiles: those tokens serve as the fixed side of its forward link and of
the backward pass of the link before it.
Token cache (cache=folder): the tokens depend on the image, its tile grid and the pre-registration, never on the checkpoint, so
with a cache every tissue tile is embedded once and stored; later runs with any checkpoint read them back. Embedding is most
of the registration time.
"""
import hashlib
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .features import embed_tiles, load_uni, tile_px
from .fields import predict_field, used_tiles
from .model import DEFAULT, load as load_model
from .tissue import tile_grid, tissue_mask
from .transform import Link, Transform


def _open(reader):
    """readers may be passed as a function that opens them: a slide is then only read when a token is not cached."""
    return reader() if callable(reader) else reader


def _lazy(make):
    box = []
    return lambda: box[0] if box else (box.append(make()) or box[0])


class MIMIR:
    """model: a released checkpoint name (default mimir_stable), a folder or a .safetensors file (mimir.model.resolve).
    uni: None (UNI from the Hugging Face Hub) or the path of a local UNI pytorch_model.bin.
    win_tiles: window side in tiles (45 = 5.1 mm; 0 = global pass only); cap: tiles per field of view."""

    def __init__(self, model=DEFAULT, uni=None, device="cuda", win_tiles=45, cap=512, batch=8, cache=None, sampling=None):
        self.device, self.win_tiles, self.cap, self.batch = device, win_tiles, cap, batch
        self.cache = Path(cache) if cache else None
        self.model = load_model(model, device)
        self.sampling = sampling or self.model.config.get("inference", {}).get("token_sampling", "tile")
        self.uni, self.tf = load_uni(uni, device)
        self._own = {}                                       # own tokens of the last few images (pairs sharing an image)

    # ---- building blocks
    def tiles(self, img):
        """(tile top-left corners [n, 2] level-0 px, tile side px) on img's tissue."""
        th, W0, H0 = img.thumb(); ps = tile_px(img.um)
        return tile_grid(tissue_mask(th), th.shape[1] / W0, (W0, H0), ps), ps

    def _tokens(self, key, tl, ps, embed):
        """embed(idx) -> [len(tl), 4, C] float16. No cache (or key None): only the tiles some FOV reads. Cache: every tile, once."""
        if self.cache is None or key is None:
            return embed(used_tiles(tl, ps, self.win_tiles, self.cap, self.sampling))
        f = self.cache / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}.npz"
        if f.exists():
            z = np.load(f)
            if np.array_equal(z["tl"], tl):                                 # same tile grid (tissue mask unchanged)
                return torch.from_numpy(z["tok"])
        tok = embed(None); self.cache.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f.stem + ".part.npz")
        np.savez(tmp, tok=tok.numpy(), tl=tl, key=np.array(key)); os.replace(tmp, f)
        return tok

    @staticmethod
    def _ident(img):                                                        # path-independent: caches can move between machines
        return None if img is None else f"{img.key}|{os.path.getsize(img.path)}"

    def own_tokens(self, img, reader, tl, ps):
        key = (str(img.path), ps)
        if key not in self._own:
            if len(self._own) >= 4:
                self._own.pop(next(iter(self._own)))
            self._own[key] = self._tokens(f"own|{self._ident(img)}|{ps}", tl, ps,
                                          lambda idx: embed_tiles(_open(reader), tl, ps, self.uni, self.tf, self.device, idx=idx)) if len(tl) else None
        return self._own[key]

    def read_through(self, reader, tl, ps, A, img_m=None, img_f=None):
        """tokens of another image (img_m) read onto these tiles (of img_f) through A (that image -> this image)."""
        if len(tl) == 0:
            return None
        A = np.asarray(A, np.float64)
        key = None if img_m is None or img_f is None else \
            f"thru|{self._ident(img_m)}|{self._ident(img_f)}|{ps}|" + ",".join(f"{v:.6f}" for v in A.ravel())
        return self._tokens(key, tl, ps, lambda idx: embed_tiles(_open(reader), tl, ps, self.uni, self.tf, self.device, idx=idx, A=A))

    def field(self, tl, ps, f_fix, f_mov, A):
        if len(tl) == 0:
            return Link(A)
        f = predict_field(self.model, tl, ps, f_fix, f_mov, self.device, self.win_tiles, self.cap, self.batch, self.sampling)
        return Link(A, **f)

    # ---- pair
    def register(self, fixed, moving, A, symmetric=True, readers=None):
        """fixed, moving: mimir.Image (same pixel size); A: pre-registration (2x3, moving -> fixed, level-0 px)
        -> (Transform moving -> fixed, timings)."""
        if abs(fixed.um - moving.um) > 1e-6 * fixed.um:
            raise ValueError(f"fixed ({fixed.um} um/px) and moving ({moving.um} um/px) must have the same pixel size")
        t = dict(embed=0.0, field=0.0); A = np.asarray(A, np.float64)

        def one(img_f, img_m, r_f, r_m, A_):
            t0 = time.time(); tl, ps = self.tiles(img_f)
            ff = self.own_tokens(img_f, r_f, tl, ps); fm = self.read_through(r_m, tl, ps, A_, img_m, img_f)
            t1 = time.time(); L = self.field(tl, ps, ff, fm, A_)
            t["embed"] += t1 - t0; t["field"] += time.time() - t1
            return L, len(tl), ps
        t0 = time.time(); rf, rm = readers or (_lazy(fixed.reader), _lazy(moving.reader)); t["embed"] += time.time() - t0
        fwd, n, ps = one(fixed, moving, rf, rm, A)
        rev = one(moving, fixed, rm, rf, cv2.invertAffineTransform(A))[0] if symmetric else None
        return Transform(fwd, rev), dict(seconds_embed=t["embed"], seconds_field=t["field"], n_tiles=int(n), tile_px=ps)

    # ---- stack
    def register_stack(self, images, As, symmetric=True, on_link=None):
        """images: consecutive sections; As[k]: pre-registration of section k+1 onto section k -> [Transform] (link k maps
        section k+1 -> section k). on_link(k, transform, info) is called as each link is done (e.g. to save it)."""
        n = len(images); readers, own, out = {}, {}, []

        def reader(k):
            if k not in readers:
                for j in [j for j in readers if j < k - 1]:
                    readers.pop(j).close()
                readers[k] = images[k].reader()
            return readers[k]

        def tokens(k):
            if k not in own:
                tl, ps = self.tiles(images[k]); own[k] = (tl, ps)
            return own[k] + (self.own_tokens(images[k], lambda: reader(k), *own[k]),)

        for k in range(n - 1):
            t0 = time.time(); A = np.asarray(As[k], np.float64)
            tl, ps, ff = tokens(k); fm = self.read_through(lambda: reader(k + 1), tl, ps, A, images[k + 1], images[k])
            te = time.time() - t0; t1 = time.time(); fwd = self.field(tl, ps, ff, fm, A); tf = time.time() - t1; rev = None
            if symmetric:
                t0 = time.time(); Ar = cv2.invertAffineTransform(A)
                tl2, _, g_own = tokens(k + 1); g_mov = self.read_through(lambda: reader(k), tl2, ps, Ar, images[k], images[k + 1])
                te += time.time() - t0; t1 = time.time(); rev = self.field(tl2, ps, g_own, g_mov, Ar); tf += time.time() - t1
            T = Transform(fwd, rev); info = dict(seconds_embed=te, seconds_field=tf, n_tiles=int(len(tl)), tile_px=ps)
            out.append(T)
            if on_link:
                on_link(k, T, info)
        for r in readers.values():
            r.close()
        return out


def to_anchor(links, ka, k, p):
    """points p (level-0 px of section k) -> the anchor section ka's frame, through the chain of links (link j: j+1 -> j).
    This is the plain chain (no stack prior); mimir.stack.Stack maps points through the reconstruction with the prior."""
    if k > ka:
        for j in range(k - 1, ka - 1, -1):
            p = links[j](p)
    elif k < ka:
        for j in range(k, ka):
            p = links[j].inverse(p)
    return p
