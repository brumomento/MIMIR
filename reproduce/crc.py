"""CRC1 optical-density correlation at 8 micrometres per pixel."""
import cv2
import numpy as np
from mimir.stack import chain
from mimir.tissue import _od, tissue_mask


def sample(img, P, shape):
    # The published scoring run uses the 2048-pixel tissue thumbnail.
    t, w, _ = img.thumb()
    q = (P.reshape(*shape, 2) * (t.shape[1] / w)).astype(np.float32)
    rgb = cv2.remap(t, q, None, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    mask = cv2.remap(tissue_mask(t).astype("uint8"), q, None, cv2.INTER_NEAREST) > 0
    return _od(rgb), mask


def ncc(a, b, m):
    x = a[m] - a[m].mean()
    y = b[m] - b[m].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def correlations(images, links, grid, H, W, h, ka, maps, plain):
    """Chain at render resolution, interpolate only the prior correction."""
    lo, hi = grid.min(0), grid.max(0)
    step = 8 / images[0].um
    nx, ny = ((hi - lo) / step).astype(int) + 1
    fine = np.stack(
        np.meshgrid(lo[0] + np.arange(nx) * step, lo[1] + np.arange(ny) * step), -1
    )
    xy = ((fine - grid[0]) / h).astype("f")
    points = fine.reshape(-1, 2)
    base = chain(links, points, ka) if links is not None else [points] * len(images)
    result = []
    prev = None
    for im, m, p, b in zip(images, maps, plain, base):
        c = (m - p).reshape(H, W, 2).astype("f")
        if links is None and maps is not plain:
            # VALIS exports absolute section coordinates.
            q = (
                cv2.remap(
                    m.reshape(H, W, 2).astype("f"),
                    xy,
                    None,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                .reshape(-1, 2)
                .astype(float)
            )
        elif maps is plain:
            q = b
        else:
            q = b + cv2.remap(
                c, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            ).reshape(-1, 2)
        cur = sample(im, q, (ny, nx))
        if prev is not None:
            result.append(ncc(prev[0], cur[0], prev[1] & cur[1]))
        prev = cur
    return dict(ncc_pairs=result, ncc_median=float(np.median(result)))
