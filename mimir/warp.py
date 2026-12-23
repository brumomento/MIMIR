"""Resample a registered pair at a chosen resolution, in the fixed image's frame.

    T, _ = MIMIR().register(fixed, moving, A)
    fixed_rgb, moving_rgb = warp_pair(fixed, moving, T, um_per_px=4)     # same size, aligned
    cv2.imwrite("overlay.png", overlay(fixed_rgb, moving_rgb)[..., ::-1])
"""
import cv2
import numpy as np

from .io import scaled


def _dense_inverse(T, W0, H0, r, step=8):
    """fixed level-0 px of every output pixel (output px j -> j * r level-0 px) mapped into the moving image by T.inverse,
    evaluated every `step` output px and interpolated bilinearly in between (the maps are smooth at that scale)."""
    w, h = int(W0 / r), int(H0 / r)
    gy, gx = np.arange(0, h + step, step), np.arange(0, w + step, step)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    q = T.inverse(np.stack([xx.ravel(), yy.ravel()], 1) * r).reshape(len(gy), len(gx), 2).astype(np.float32)
    uy, ux = np.meshgrid(np.arange(h, dtype=np.float32) / step, np.arange(w, dtype=np.float32) / step, indexing="ij")
    mx = cv2.remap(q[..., 0], ux, uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(q[..., 1], ux, uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return mx, my


def warp_pair(fixed, moving, T, um_per_px=4.0, background=255):
    """-> (fixed, moving resampled onto the fixed image) as RGB uint8 arrays at um_per_px."""
    f, W0, H0 = scaled(fixed, um_per_px=um_per_px)
    m, Wm, _ = scaled(moving, um_per_px=um_per_px)
    r = W0 / f.shape[1]; s = m.shape[1] / Wm
    mx, my = _dense_inverse(T, W0, H0, r)
    out = cv2.remap(m, mx * s, my * s, cv2.INTER_LINEAR, borderValue=(background,) * 3)
    return f[:out.shape[0], :out.shape[1]], out


def overlay(fixed_rgb, moving_rgb):
    """two-colour overlay of the hematoxylin-like darkness: fixed in magenta, moving in green, aligned tissue dark."""
    a = 255 - cv2.cvtColor(fixed_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = 255 - cv2.cvtColor(moving_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    out = np.stack([255 - b, 255 - a, 255 - b], -1)
    return np.clip(out, 0, 255).astype(np.uint8)
