"""Stain-agnostic tissue mask and the tile grid on it.

Two cues on a thumbnail, both measured against the slide's OWN glass so any stain (H&E, IHC, special stains) and tinted glass
work: optical density above the background, and texture (local std of that density; glass is flat, tissue has nuclei and
fibres). Thresholds adapt per slide (Otsu on the textured pixels); then a small closing, speck-sized holes filled (real holes
such as lumens and alveoli kept), specks and dark grey compact marks (scanner crosses, pen) removed.
"""
import cv2
import numpy as np


def _od(rgb):
    x = rgb.astype(np.float32)
    v = x.mean(-1)
    bg = x[v >= np.percentile(v, 99)].mean(0) if (v >= np.percentile(v, 99)).any() else np.full(3, 255.0)   # white point
    return -np.log(np.clip(x / np.clip(bg, 1, 255), 1 / 255, 1)).mean(-1)


def tissue_mask(rgb, min_frac=0.001, min_hole=12):
    """bool [H, W] tissue mask of an RGB thumbnail; holes larger than min_hole px (at a 1024-px long edge) are kept."""
    H, W = rgb.shape[:2]; s = max(H, W) / 1024.0                         # parameters are defined at a 1024-px long edge
    od = _od(rgb)
    r = max(2, int(round(4 / s)))                                        # texture window ~ 8 px at 1024 (~20-150 um on these slides)
    mu = cv2.blur(od, (2 * r + 1, 2 * r + 1)); tex = np.sqrt(np.clip(cv2.blur(od * od, (2 * r + 1, 2 * r + 1)) - mu * mu, 0, None))
    # background statistics from pixels that are both flat AND light (glass, tinted or not): flatness alone also picks up
    # large uniform tissue regions (e.g. a pale lesion filling most of the image)
    flat = (tex <= np.percentile(tex, 30)) & (od <= np.percentile(od, 30))
    bg_od, bg_tex = (np.median(od[flat]), np.percentile(tex[flat], 90)) if flat.any() else (0.0, 0.0)
    bg_spread = (np.percentile(od[flat], 90) - bg_od) if flat.any() else 0.0    # uneven tint of this slide's glass
    t_tex = max(2.5 * bg_tex, 0.01)
    lt = np.log(tex + 1e-4)
    if (tex > t_tex).sum() > 50:                                         # adaptive: Otsu on log texture of candidate pixels
        u8 = np.clip((lt - lt.min()) / (lt.max() - lt.min() + 1e-6) * 255, 0, 255).astype(np.uint8)
        t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t_tex = max(t_tex, float(np.exp(lt.min() + t / 255 * (lt.max() - lt.min())) - 1e-4) * 0.5)
    m = ((tex > t_tex) & (od > bg_od + 0.02)) | (od > bg_od + max(0.12, 4 * bg_spread))   # textured, or clearly denser than (unevenly tinted) glass
    k = max(3, int(round(5 / s)) | 1)                                # small closing: don't bridge air spaces / lumens
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # keep real holes (alveoli, lumens, vessels: structure the pre-registration uses), fill only specks
    nh, hl, hs, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), connectivity=4)
    small = np.zeros(nh, bool); small[1:] = hs[1:, cv2.CC_STAT_AREA] < min_hole * (max(H, W) / 1024) ** 2
    m = (m.astype(bool) | small[hl]).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    v = rgb.astype(np.float32).mean(-1); sat = rgb.astype(np.float32).max(-1) - rgb.astype(np.float32).min(-1)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < min_frac * m.size:
            continue
        px = lab == i
        if a < 0.02 * m.size and np.median(v[px]) < 70 and np.median(sat[px]) < 25:   # dark, grey, compact: marks / pen
            continue
        keep[i] = True
    return keep[lab]


def tile_grid(mask, scale, dims, ps, min_tissue=0.25):
    """level-0 top-left corners (float64 [n, 2]) of the ps x ps tiles on a regular ps grid that are >= min_tissue tissue.
    mask: bool thumbnail mask, scale = thumbnail px per level-0 px, dims = (W0, H0)."""
    W0, H0 = dims; m = mask.astype(np.uint8) * 255; th, tw = m.shape; out = []
    for x in range(0, W0 - ps + 1, ps):
        for y in range(0, H0 - ps + 1, ps):
            x1, y1 = int(x * scale), int(y * scale)
            x2, y2 = min(int((x + ps) * scale), tw - 1), min(int((y + ps) * scale), th - 1)
            if x2 <= x1 or y2 <= y1:
                continue
            roi = m[y1:y2, x1:x2]
            if roi.size > 0 and roi.mean() / 255.0 >= min_tissue:
                out.append([x, y])
    return np.array(out, dtype=np.float64).reshape(-1, 2)
