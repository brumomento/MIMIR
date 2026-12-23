"""Whole-slide inference: one model, a global pass over the whole tissue plus overlapping 5 mm windows.

Every field of view (FOV) is normalised by the bounding box of its tiles' top-left corners; tokens sit at the quadrant-cell
centres. A FOV field is a map moving -> fixed in pre-registered coordinates (the moving tiles were read through the
pre-registration onto the fixed tile grid).
  global   <= cap tiles sampled over the whole tissue (seed 0)
  windows  squares of win_tiles x win_tiles tiles on a stride of win/2, each with >= 96 tiles (<= cap sampled, seed k); weighted
           by sin^2 tapers, which sum to exactly 1 at 50 % overlap (partition of unity), renormalised near the tissue border.
           Windows act on the same pre-registered tiles as the global pass (no re-read), so they also absorb the global
           correction; the global field is kept only where no window reaches.
  sampling a FOV reads <= 4 * cap tokens: "tile" (as most models were trained) = all four quadrants of <= cap tiles; "quad"
           (the quadrant-sampling ablation models) = 4 * cap quadrants drawn freely among the FOV's tiles. Each checkpoint's
           config names the sampling it was trained with.
Inference batches FOVs of equal token count only, so a field never depends on the batch size or on the other FOVs.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .features import QUAD_OFFSETS

G = 256                                                               # resolution of the stored field (per pair)
MIN_WINDOW_TILES = 96


def normalize(tl):
    """bounding box -> (center [2], half extent): normalised coords = (p - center) / half in [-1, 1]."""
    lo, hi = tl.min(0), tl.max(0)
    return ((hi + lo) / 2.0).astype(np.float64), float((hi - lo).max() / 2.0)


def field_at(field, cn):
    """field [2, G, G] over [-1, 1]^2 (align_corners) at normalised points cn -> displacements (normalised units)."""
    t = torch.as_tensor(cn).float()
    return F.grid_sample(field[None].float(), t[None, None], mode="bilinear", align_corners=True, padding_mode="border")[0, :, 0].T


class FOVField:
    def __init__(self, field, center, half):
        self.field, self.center, self.half = field.float().cpu(), np.asarray(center, np.float64), float(half)

    def disp(self, p):
        return field_at(self.field, torch.from_numpy((p - self.center) / self.half)).double().numpy() * self.half

    def forward(self, p):
        return p + self.disp(p)


def window_boxes(tl, ps, win_tiles, min_tiles=MIN_WINDOW_TILES):
    """windows covering the tissue at 50 % overlap -> [(x0, y0, side)] in level-0 px (win_tiles <= 0: none, global pass only)."""
    if win_tiles <= 0:
        return []
    side = win_tiles * ps; st = side * 0.5
    lo = tl.min(0); hi = tl.max(0) + ps
    xs = np.arange(lo[0] - side / 2, hi[0], st); ys = np.arange(lo[1] - side / 2, hi[1], st)
    boxes = []
    for y0 in ys:
        for x0 in xs:
            if np.all((tl >= [x0, y0]) & (tl + ps <= [x0 + side, y0 + side]), axis=1).sum() >= min_tiles:
                boxes.append((float(x0), float(y0), float(side)))
    return boxes


def taper(p, box):
    x0, y0, s = box
    t = np.clip((p - [x0, y0]) / s, 0, 1)
    return (np.sin(np.pi * t[:, 0]) ** 2) * (np.sin(np.pi * t[:, 1]) ** 2)


def blend(fovs, boxes, p):
    """partition-of-unity blend of window fields at points p -> displacement (px), and the summed taper weight."""
    num = np.zeros_like(p); den = np.zeros(len(p))
    for f, b in zip(fovs, boxes):
        w = taper(p, b); m = w > 0
        if m.any():
            num[m] += w[m, None] * f.disp(p[m]); den[m] += w[m]
    out = np.zeros_like(p); ok = den > 1e-6
    out[ok] = num[ok] / den[ok, None]
    return out, den


def fov_tiles(tl, ps, win_tiles=45, cap=512):
    """indices of the tiles each FOV reads: global (<= cap, seed 0) and one array per window (<= cap, seed k). Depends only on
    the fixed tile grid, so only np.unique of all of them needs embedding (used_tiles)."""
    gi = np.sort(np.random.default_rng(0).choice(len(tl), min(cap, len(tl)), replace=False))
    boxes, wins = window_boxes(tl, ps, win_tiles), []
    for k, (x0, y0, sd) in enumerate(boxes):
        ins = np.flatnonzero(np.all((tl >= [x0, y0]) & (tl + ps <= [x0 + sd, y0 + sd]), axis=1))
        if len(ins) > cap:
            ins = np.sort(np.random.default_rng(k).choice(ins, cap, replace=False))
        wins.append(ins)
    return gi, boxes, wins


def fov_tokens(tl, ps, win_tiles=45, cap=512, sampling="tile"):
    """-> window boxes, [(tile index [m], quadrant index [m])] for the global FOV and then each window (m <= 4 * cap)."""
    gi, boxes, wins = fov_tiles(tl, ps, win_tiles, cap)
    if sampling == "tile":                                              # whole tiles: exactly fov_tiles' selection
        whole = lambda i: (np.repeat(i, 4), np.tile(np.arange(4), len(i)))
        return boxes, [whole(gi)] + [whole(w) for w in wins]
    if sampling != "quad":
        raise ValueError(f"sampling {sampling!r}: 'tile' or 'quad'")

    def quads(cand, seed):                                              # every quadrant when they fit, else 4 * cap of them
        n = 4 * len(cand)
        q = np.arange(n) if n <= 4 * cap else np.sort(np.random.default_rng(seed).choice(n, 4 * cap, replace=False))
        return cand[q // 4], q % 4
    inside = lambda x0, y0, sd: np.flatnonzero(np.all((tl >= [x0, y0]) & (tl + ps <= [x0 + sd, y0 + sd]), axis=1))
    return boxes, [quads(np.arange(len(tl)), 0)] + [quads(inside(*b), k) for k, b in enumerate(boxes)]


def used_tiles(tl, ps, win_tiles=45, cap=512, sampling="tile"):
    return np.unique(np.concatenate([ti for ti, _ in fov_tokens(tl, ps, win_tiles, cap, sampling)[1]]))


def token_positions(tl, ps):
    offs = np.asarray(QUAD_OFFSETS, np.float64) * ps
    return (tl[:, None, :] + offs[None]).reshape(-1, 2)


@torch.no_grad()
def predict_fovs(model, fovs, device, batch=8):
    """fovs: [dict(f_fix [m, C], f_mov [m, C], pos [m, 2] px, tl [k, 2] px)] -> [FOVField]. Only FOVs with the same token count
    share a batch (no subsampling); out of memory -> the batch is halved."""
    counts = [len(f["pos"]) for f in fovs]; groups = {}
    for j in np.argsort(counts, kind="stable")[::-1]:
        groups.setdefault(counts[j], []).append(int(j))
    out = [None] * len(fovs)
    while True:
        todo = [g[k:k + batch] for g in groups.values() for k in range(0, len(g), batch) if out[g[k]] is None]
        if not todo:
            return out
        try:
            for idx in todo:
                norms = [normalize(fovs[j]["tl"]) for j in idx]
                ff = torch.stack([fovs[j]["f_fix"].float() for j in idx]).to(device)
                fm = torch.stack([fovs[j]["f_mov"].float() for j in idx]).to(device)
                cn = torch.stack([torch.from_numpy((fovs[j]["pos"] - c) / h).float() for j, (c, h) in zip(idx, norms)]).to(device)
                field = model(ff, fm, cn, cn)
                for k, j in enumerate(idx):
                    out[j] = FOVField(field[k], *norms[k])
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            batch = max(1, batch // 2)


@torch.no_grad()
def predict_field(model, tl, ps, f_fix, f_mov, device="cuda", win_tiles=45, cap=512, batch=8, sampling="tile"):
    """one pair's field (global pass + blended windows) on the fixed tile grid tl, tokens [n, 4, C] ->
    dict(field [2, G, G] in the global FOV's normalised coords, center, half)."""
    model.eval()
    Ff, Fm = torch.as_tensor(f_fix).float(), torch.as_tensor(f_mov).float()
    boxes, sel = fov_tokens(tl, ps, win_tiles, cap, sampling); offs = np.asarray(QUAD_OFFSETS, np.float64) * ps

    def fov(ti, qi):                                                    # tokens tile-major, quadrant-minor (as token_positions)
        tt, qq = torch.as_tensor(ti), torch.as_tensor(qi)
        return dict(f_fix=Ff[tt, qq], f_mov=Fm[tt, qq], pos=tl[ti] + offs[qi], tl=tl[np.unique(ti)])
    gf = predict_fovs(model, [fov(*sel[0])], device, batch)[0]
    center, half = gf.center, gf.half
    t = np.linspace(-1, 1, G); yy, xx = np.meshgrid(t, t, indexing="ij")
    u = np.stack([xx.ravel(), yy.ravel()], 1) * half + center
    v = gf.forward(u)
    if boxes:
        d, cov = blend(predict_fovs(model, [fov(*s) for s in sel[1:]], device, batch), boxes, u)
        v = np.where((cov > 1e-6)[:, None], u + d, v)
    return dict(field=torch.from_numpy(((v - u) / half).T.reshape(2, G, G)).float(), center=center, half=half)
