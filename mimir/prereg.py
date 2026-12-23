"""Pre-registration: NGF bounded affine (stain-agnostic; normalised gradient fields, Haber & Modersitzki 2006).

On a shared render (long edge 1024 px of the larger image):
  1. centroid     grey-weighted tissue centres of mass on top of each other
  2. translation  NGF^2 for every integer translation at once (three FFT cross-correlations), normalised by the tissue union
  3. rotation     360 deg sweep (3 deg steps) at 256 px, translation re-fitted by FFT at each angle; the top 3 hypotheses
                  refined locally (angle, tx, ty; Nelder-Mead) at 512 px, the best of them again at full render
  4. linear       + isotropic scale (smoothly bounded to +-8%), then + area-preserving directional stretch (<= 7%): searched
                  at 512 px from the rigid and the similarity optimum, polished at full render
n = grad I / sqrt(|grad I|^2 + eps^2) on the inverted grey image, eps = 0.2 x mean tissue gradient. The squared dot product
ignores gradient sign, so it works across stains (H&E vs IHC), unlike intensity NCC. The bounds stay within physical paraffin
distortion: no free shear, no runaway scale.

The NGF objective of the local refinements runs on `device` (torch; same operations as OpenCV, ~0.3 ms per evaluation on GPU).
"""
import time

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.signal import fftconvolve

from .tissue import tissue_mask

RENDER = 1024
SCALE_MAX, ANISO_MAX = np.log(1.08), np.log(1.07)


def grey(rgb):
    return 1.0 - cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def ngf(g, mask, sigma=1.0):
    g = cv2.GaussianBlur(g, (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    mag = np.sqrt(gx ** 2 + gy ** 2)
    eps = 0.2 * (mag[mask].mean() if mask.any() else mag.mean()) + 1e-6
    d = np.sqrt(mag ** 2 + eps ** 2)
    return gx / d * mask, gy / d * mask


def score(ref_n, ref_m, mov_g, mov_m, D, shape, sigma):
    """NGF^2 of the moving image warped by D (2x3, mov px -> ref px) over the tissue overlap / tissue union."""
    H, W = shape
    g = cv2.warpAffine(mov_g, D, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(mov_m.astype(np.uint8), D, (W, H), flags=cv2.INTER_NEAREST) > 0
    mx, my = ngf(g, m, sigma)
    ov = ref_m & m
    return float(((ref_n[0] * mx + ref_n[1] * my) ** 2)[ov].sum() / max(1, (ref_m | m).sum()))


def _gauss_sep(sigma):
    import torch
    k = int(round(sigma * 4 * 2 + 1)) | 1                    # = OpenCV's automatic kernel size for float images
    x = torch.arange(k, dtype=torch.float32) - k // 2; g = torch.exp(-x ** 2 / (2 * sigma * sigma)); return g / g.sum()


def make_scorer(ref_n, ref_m, mov_g, mov_m, shape, sigma, device):
    """D (2x3 float32, mov px -> ref px) -> score(ref_n, ref_m, mov_g, mov_m, D, shape, sigma), evaluated on `device`."""
    if device == "cpu":
        return lambda D: score(ref_n, ref_m, mov_g, mov_m, D, shape, sigma)
    import torch, torch.nn.functional as F
    H, W = shape; dv = torch.device(device)
    rx, ry = (torch.from_numpy(np.ascontiguousarray(a)).to(dv) for a in ref_n); rm = torch.from_numpy(ref_m).to(dv)
    mg = torch.from_numpy(np.ascontiguousarray(mov_g, np.float32)).to(dv)[None, None]
    mm = torch.from_numpy(mov_m.astype(np.float32)).to(dv)[None, None]; h0, w0 = mov_g.shape
    g1 = _gauss_sep(sigma).to(dv)
    sob_d = torch.tensor([-1.0, 0, 1], device=dv); sob_s = torch.tensor([1.0, 2, 1], device=dv)
    yy, xx = torch.meshgrid(torch.arange(H, device=dv, dtype=torch.float32), torch.arange(W, device=dv, dtype=torch.float32), indexing="ij")
    P = torch.stack([xx, yy, torch.ones_like(xx)], -1)
    conv = lambda x, kx, ky: F.conv2d(F.conv2d(F.pad(x, (len(kx) // 2, len(kx) // 2, len(ky) // 2, len(ky) // 2), mode="reflect"),
                                               kx.view(1, 1, 1, -1)), ky.view(1, 1, -1, 1))

    def f(D):
        Di = torch.from_numpy(np.linalg.inv(np.vstack([D.astype(np.float64), [0, 0, 1]]))[:2].astype(np.float32)).to(dv)
        q = P @ Di.T                                                           # dst -> src px (cv2.warpAffine semantics)
        grid = torch.stack([2 * q[..., 0] / (w0 - 1) - 1, 2 * q[..., 1] / (h0 - 1) - 1], -1)[None]
        g = F.grid_sample(mg, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        m = F.grid_sample(mm, grid, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0] > 0.5
        g = conv(g, g1, g1)
        gx = conv(g, sob_d, sob_s)[0, 0] / 8; gy = conv(g, sob_s, sob_d)[0, 0] / 8
        mag = torch.sqrt(gx * gx + gy * gy); eps = 0.2 * (mag[m].mean() if m.any() else mag.mean()) + 1e-6
        d = torch.sqrt(mag * mag + eps * eps); mx, my = gx / d * m, gy / d * m
        return float((((rx * mx + ry * my) ** 2) * (rm & m)).sum() / max(1, int((rm | m).sum())))
    return f


def fft_translation(ref_n, ref_m, mov_n, mov_m):
    """NGF^2 for every integer translation of the moving NGF onto the reference -> (best dx, dy, score)."""
    rx, ry = ref_n; mx, my = mov_n
    flip = lambda a: a[::-1, ::-1]
    num = (fftconvolve(rx * rx, flip(mx * mx)) + 2 * fftconvolve(rx * ry, flip(mx * my)) + fftconvolve(ry * ry, flip(my * my)))
    ov = fftconvolve(ref_m.astype(np.float32), flip(mov_m.astype(np.float32)))
    s = num / np.maximum(ref_m.sum() + mov_m.sum() - ov, 1)
    i, j = np.unravel_index(np.argmax(s), s.shape)
    return j - (mov_m.shape[1] - 1), i - (mov_m.shape[0] - 1), float(s[i, j])


def rot_about(c, ang, dx=0.0, dy=0.0):
    D = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), float(ang), 1.0)
    D[0, 2] += dx; D[1, 2] += dy
    return D


def a3(M):
    return np.vstack([M, [0, 0, 1]])


def lin_about(c, q):
    """q = [angle deg, tx, ty, (u_scale), (u_aniso, phi deg)] -> 2x3 about centre c. Isotropic scale exp(SCALE_MAX tanh u),
    area-preserving stretch exp(+-ANISO_MAX tanh v / 2) along direction phi."""
    L = cv2.getRotationMatrix2D((0.0, 0.0), float(q[0]), 1.0)[:, :2].copy()
    if len(q) > 3:
        L = np.exp(SCALE_MAX * np.tanh(q[3])) * L
    if len(q) > 5:
        f = np.deg2rad(q[5]); Q = np.array([[np.cos(f), -np.sin(f)], [np.sin(f), np.cos(f)]])
        a_ = ANISO_MAX * np.tanh(q[4])
        L = L @ (Q @ np.diag([np.exp(a_ / 2), np.exp(-a_ / 2)]) @ Q.T)
    c = np.asarray(c, np.float64)
    return np.c_[L, c - L @ c + [q[1], q[2]]]


def _com(g, m):
    """intensity-weighted centre of mass (x, y) of g inside mask m."""
    w = g * m; s = w.sum()
    if s <= 0:
        return np.argwhere(m).mean(0)[::-1] if m.any() else np.array([g.shape[1] / 2, g.shape[0] / 2])
    return np.array([(w.sum(0) * np.arange(g.shape[1])).sum(), (w.sum(1) * np.arange(g.shape[0])).sum()]) / s


def ngf_affine(ref_rgb, mov_rgb, device="cuda", sweep=3.0, top=3, sweep_px=256):
    """ref_rgb, mov_rgb: renders on a common pixel grid -> ({rigid, sim, aff}: 2x3 mov px -> ref px), info."""
    t0 = time.time()
    g_r, g_m = grey(ref_rgb), grey(mov_rgb)
    m_r, m_m = tissue_mask(ref_rgb), tissue_mask(mov_rgb)
    c_r, c_m = _com(g_r, m_r), _com(g_m, m_m)
    T0 = np.array([[1.0, 0, c_r[0] - c_m[0]], [0, 1.0, c_r[1] - c_m[1]]])
    sc = min(1.0, sweep_px / max(ref_rgb.shape[:2]))
    S, Si = np.diag([sc, sc, 1.0]), np.diag([1 / sc, 1 / sc, 1.0])
    rs = cv2.resize(g_r, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); rms = cv2.resize(m_r.astype(np.uint8), (rs.shape[1], rs.shape[0])) > 0
    ref_n = ngf(rs, rms, 1.0)
    cands = []
    for ang in np.arange(0, 360, sweep):
        D = (S @ a3(rot_about(c_r, ang)) @ a3(T0) @ Si)[:2]
        g = cv2.warpAffine(cv2.resize(g_m, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), D.astype(np.float32),
                           (rs.shape[1], rs.shape[0]), borderValue=0)
        mm = cv2.warpAffine(cv2.resize(m_m.astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST), D.astype(np.float32),
                            (rs.shape[1], rs.shape[0]), flags=cv2.INTER_NEAREST) > 0
        dx, dy, s = fft_translation(ref_n, rms, ngf(g, mm, 1.0), mm)
        cands.append((s, ang, dx / sc, dy / sc))
    cands.sort(reverse=True)
    full = max(ref_rgb.shape[:2])

    def render(size):
        f = size / full
        if f >= 1:
            return f, g_r, m_r, g_m, m_m
        rr = cv2.resize(g_r, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); mg = cv2.resize(g_m, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        return (f, rr, cv2.resize(m_r.astype(np.uint8), (rr.shape[1], rr.shape[0])) > 0,
                mg, cv2.resize(m_m.astype(np.uint8), (mg.shape[1], mg.shape[0])) > 0)

    def refine(p, size):                                       # rigid (angle, tx, ty)
        f = size / full; Sf, Sfi = np.diag([f, f, 1.0]), np.diag([1 / f, 1 / f, 1.0])
        rr = cv2.resize(g_r, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); rm = cv2.resize(m_r.astype(np.uint8), (rr.shape[1], rr.shape[0])) > 0
        mg = cv2.resize(g_m, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); mmk = cv2.resize(m_m.astype(np.uint8), (mg.shape[1], mg.shape[0])) > 0
        sc_ = make_scorer(ngf(rr, rm, 1.0), rm, mg, mmk, rr.shape, 1.0, device)
        D_of = lambda q: (Sf @ a3(rot_about(c_r, q[0], q[1], q[2])) @ a3(T0) @ Sfi)[:2].astype(np.float32)
        return minimize(lambda q: -sc_(D_of(q)), p, method="Nelder-Mead",
                        options=dict(initial_simplex=[p, p + [1.0, 0, 0], p + [0, 4 / f, 0], p + [0, 0, 4 / f]], xatol=1e-2, fatol=1e-6, maxiter=200))
    rs_ = [refine(np.array([a_, dx_, dy_]), 512) for _, a_, dx_, dy_ in cands[:top]]
    r = refine(min(rs_, key=lambda x: x.fun).x, full); best = (r.fun, r.x)
    out = {"rigid": ((a3(rot_about(c_r, best[1][0], best[1][1], best[1][2])) @ a3(T0))[:2], -best[0])}

    def lin_obj(size):
        f, rr, rm, mg, mmk = render(size); Sf, Sfi = np.diag([f, f, 1.0]), np.diag([1 / f, 1 / f, 1.0])
        sc_ = make_scorer(ngf(rr, rm, 1.0), rm, mg, mmk, rr.shape, 1.0, device)
        return lambda q: -sc_((Sf @ a3(lin_about(c_r, q)) @ a3(T0) @ Sfi)[:2].astype(np.float32))
    obj, polish = lin_obj(512), lin_obj(full)
    nm = lambda f_, q0, steps, it=600: minimize(f_, q0, method="Nelder-Mead", options=dict(
        initial_simplex=[q0] + [q0 + np.eye(len(q0))[i] * steps[i] for i in range(len(q0))], maxiter=it, xatol=2e-2, fatol=1e-6))
    for name, p0, steps in (("sim", np.r_[best[1], 0.0], [1.0, 4, 4, 0.2]), ("aff", np.r_[best[1], 0.0, 0.0, 0.0], [1.0, 4, 4, 0.2, 0.2, 30])):
        r = nm(obj, p0, steps)
        if name == "aff":                                    # also from the similarity optimum; keep the better
            r2 = nm(obj, np.r_[out["sim"][2], 0.0, 0.0], steps)
            r = r2 if r2.fun < r.fun else r
        r = nm(polish, r.x, [0.2, 1, 1, 0.05] + ([0.05, 10] if name == "aff" else []), it=120)
        out[name] = ((a3(lin_about(c_r, r.x)) @ a3(T0))[:2], -r.fun, r.x)
    info = dict(ngf=-best[0], ang=float(best[1][0] % 360), ngf_sim=out["sim"][1], ngf_aff=out["aff"][1], seconds=time.time() - t0)
    for k in ("sim", "aff"):
        sv = np.linalg.svd(out[k][0][:, :2], compute_uv=False)
        info[f"{k}_scale_pct"] = float(100 * (np.sqrt(sv[0] * sv[1]) - 1)); info[f"{k}_aniso_pct"] = float(100 * (sv[0] / sv[1] - 1))
    return {k: v[0] for k, v in out.items()}, info


def renders(ref_thumb, mov_thumb, size=RENDER):
    """both thumbnails (rgb, W0, H0) on one grid: s = size / longest level-0 edge of the two -> (ref, mov, s)."""
    (rr, Wr, Hr), (rm, Wm, Hm) = ref_thumb, mov_thumb
    s = size / max(Wr, Hr, Wm, Hm)
    rs = lambda im, W, H: cv2.resize(im, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)
    return rs(rr, Wr, Hr), rs(rm, Wm, Hm), s


def to_level0(D, s):
    return (np.diag([1 / s, 1 / s, 1.0]) @ a3(D) @ np.diag([s, s, 1.0]))[:2]


def preregister(fixed, moving, device="cuda"):
    """mimir.io.Image fixed, moving -> dict(A = 2x3 bounded affine moving -> fixed level-0 px, A_rigid, A_sim, info)."""
    ref, mov, s = renders(fixed.thumb(), moving.thumb())
    Ds, info = ngf_affine(ref, mov, device=device)
    return dict(A=to_level0(Ds["aff"], s), A_rigid=to_level0(Ds["rigid"], s), A_sim=to_level0(Ds["sim"], s), info=info)
