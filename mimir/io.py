"""Images: full-resolution readers, thumbnails and the tile reader that feeds UNI.

An Image is a whole-slide (or large) image with a known pixel size. Coordinates are level-0 pixels (x, y) throughout.
Pyramidal slides (svs, tiff, ndpi, mrxs, ... through OpenSlide; channel-planar OME-TIFF through tifffile) are read tile by
tile; flat images (png, jpg, untiled tiff) are decoded into memory.
"""
import json
from pathlib import Path

import cv2
import numpy as np

RS = 224                                                   # UNI input size
TIFF_SUFFIXES = (".tif", ".tiff", ".svs")                                  # pyramids read with tifffile (as in the paper)
OPENSLIDE_SUFFIXES = (".ndpi", ".mrxs", ".scn", ".vms", ".vmu", ".bif", ".svslide")


class ArrReader:
    """in-memory full-resolution image; read() returns white outside the image."""

    def __init__(self, a):
        self.a = a; self.height, self.width = a.shape[:2]

    def read(self, x, y, w, h):
        H, W = self.a.shape[:2]
        out = np.full((h, w, 3), 255, np.uint8)
        xs, ys, xe, ye = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if xe > xs and ye > ys:
            out[ys - y:ye - y, xs - x:xe - x] = self.a[ys:ye, xs:xe]
        return out

    def close(self):
        pass


class SlideReader:
    """level-0 reader for pyramidal slides, white outside the slide. Channel-planar OME-TIFFs are read with tifffile + zarr
    (OpenSlide returns one plane replicated as grey for those); other pyramids with OpenSlide; a TIFF that OpenSlide cannot
    open is decoded into memory."""

    def __init__(self, path):
        self.path, self.planar, self.flat, self._os, self._tif = str(path), False, False, None, None
        try:
            import tifffile
            tif = tifffile.TiffFile(self.path); shp = tif.series[0].levels[0].shape
            if len(shp) == 3 and shp[0] in (3, 4):
                import zarr
                self._tif = tif; self._z = zarr.open(tif.series[0].aszarr(), mode="r")["0"]
                self.planar = True; self.height, self.width = shp[1], shp[2]
            else:
                tif.close()
        except Exception:
            self._tif = None
        if not self.planar:
            import openslide
            try:
                self._os = openslide.OpenSlide(self.path); self.width, self.height = self._os.dimensions
            except openslide.OpenSlideError:
                self._img = load_rgb(self.path); self.height, self.width = self._img.shape[:2]; self.flat = True

    def read(self, x, y, w, h):
        if not self.planar and not self.flat:
            return np.array(self._os.read_region((int(x), int(y)), 0, (w, h)).convert("RGB"))
        x0, y0 = max(0, int(x)), max(0, int(y)); x1, y1 = min(self.width, int(x) + w), min(self.height, int(y) + h)
        out = np.full((h, w, 3), 255, np.uint8)
        if x1 > x0 and y1 > y0:
            c = self._img[y0:y1, x0:x1] if self.flat else np.asarray(self._z[:, y0:y1, x0:x1]).transpose(1, 2, 0)
            out[y0 - int(y):y0 - int(y) + c.shape[0], x0 - int(x):x0 - int(x) + c.shape[1]] = c
        return out

    def close(self):
        if self._os is not None:
            self._os.close()
        if self._tif is not None:
            self._tif.close()


def _tiff_pyramid(path):
    path = Path(path)
    if path.suffix.lower() not in TIFF_SUFFIXES:
        return False
    import tifffile
    try:
        with tifffile.TiffFile(str(path)) as t:
            return len(t.series[0].levels) > 1
    except Exception:
        return False


def _is_pyramid(path):
    return _tiff_pyramid(path) or Path(path).suffix.lower() in OPENSLIDE_SUFFIXES


def load_rgb(path):
    """whole image as RGB uint8 (jpg/png via OpenCV, flat TIFF via tifffile)."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(str(path))
        if a.ndim == 3 and a.shape[0] in (3, 4):
            a = a.transpose(1, 2, 0)
        return np.ascontiguousarray(a[..., :3])
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"cannot read {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def slide_mpp(path):
    """pixel size (um/px) stored in a slide's metadata, or None."""
    try:
        import openslide
        with openslide.OpenSlide(str(path)) as s:
            v = s.properties.get(openslide.PROPERTY_NAME_MPP_X)
            if v:
                return float(v)
    except Exception:
        pass
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as t:
            if t.ome_metadata and 'PhysicalSizeX="' in t.ome_metadata:
                return float(t.ome_metadata.split('PhysicalSizeX="')[1].split('"')[0])
    except Exception:
        pass
    return None


class Image:
    """an image on disk with its pixel size (um/px; read from the slide's metadata when not given).
    cache_dir: optional folder for thumbnails (<cache_dir>/<key>_<long edge>.png); key defaults to the file name."""

    def __init__(self, path, um_per_px=None, key=None, cache_dir=None):
        self.path = Path(path)
        if um_per_px is None:
            um_per_px = slide_mpp(self.path)
            if um_per_px is None:
                raise ValueError(f"{self.path}: no pixel size in the file's metadata; pass um_per_px")
        self.um = float(um_per_px)
        self.key = key or self.path.stem
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._thumb = None

    def __repr__(self):
        return f"Image({str(self.path)!r}, um_per_px={self.um:g})"

    def reader(self):
        """full-resolution reader (flat images are decoded into memory)."""
        if _is_pyramid(self.path):
            return SlideReader(self.path)
        return ArrReader(load_rgb(self.path))

    def thumb(self, long_edge=2048):
        """(rgb, W0, H0): area-downsampled thumbnail with a long edge of `long_edge` px."""
        if self._thumb is not None:
            return self._thumb
        f = self.cache_dir / f"{self.key}_{long_edge}.png" if self.cache_dir else None
        if f is not None and f.exists():
            m = json.load(open(f.with_suffix(".json")))
            self._thumb = (cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), m["W0"], m["H0"]); return self._thumb
        t, W0, H0 = scaled(self, long_edge=long_edge)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(f), cv2.cvtColor(t, cv2.COLOR_RGB2BGR)); json.dump(dict(W0=W0, H0=H0), open(f.with_suffix(".json"), "w"))
        self._thumb = (t, W0, H0); return self._thumb

    @property
    def dims(self):
        _, W0, H0 = self.thumb(); return W0, H0


def scaled(img, long_edge=None, um_per_px=None):
    """the whole image downsampled (area) to a long edge of `long_edge` px or to a pixel size of `um_per_px`
    -> (rgb, W0, H0). Reads the coarsest pyramid level that is still at least that fine."""
    path = img.path
    if _tiff_pyramid(path):
        import tifffile
        with tifffile.TiffFile(str(path)) as tif:
            lv = tif.series[0].levels
            hw = lambda s: (s[1], s[2]) if s[0] in (3, 4) else (s[0], s[1])
            H0, W0 = hw(lv[0].shape)
            s = long_edge / max(W0, H0) if long_edge else img.um / um_per_px
            tw, th = max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))
            ch = lv[0]
            for l in lv:
                h, w = hw(l.shape)
                if w >= tw and h >= th:
                    ch = l
            a = ch.asarray()
        if a.ndim == 3 and a.shape[0] in (3, 4):
            a = a.transpose(1, 2, 0)
        return cv2.resize(np.ascontiguousarray(a[..., :3]), (tw, th), interpolation=cv2.INTER_AREA), W0, H0
    if _is_pyramid(path):
        import openslide
        with openslide.OpenSlide(str(path)) as sl:
            W0, H0 = sl.dimensions
            s = long_edge / max(W0, H0) if long_edge else img.um / um_per_px
            tw, th = max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))
            lvl = max([i for i, d in enumerate(sl.level_downsamples) if d <= 1 / s] or [0])
            a = np.array(sl.read_region((0, 0), lvl, sl.level_dimensions[lvl]).convert("RGB"))
        return cv2.resize(a, (tw, th), interpolation=cv2.INTER_AREA), W0, H0
    rgb = load_rgb(path); H0, W0 = rgb.shape[:2]
    s = long_edge / max(W0, H0) if long_edge else img.um / um_per_px
    return cv2.resize(rgb, (max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))), interpolation=cv2.INTER_AREA), W0, H0


def read_patch(reader, center, A, R, ps):
    """ps x ps tile centred on `center` (level-0 px of the FIXED image) read from `reader` through A (2x3, fixed -> this
    image) and rotated by R (2x2, this image -> fixed) into the fixed image's orientation; resized to 224 px (area when
    downsampling, linear when upsampling)."""
    cx, cy = A @ np.array([center[0], center[1], 1.0])
    pad = int(ps * 0.8); big = ps + 2 * pad
    x0, y0 = int(round(cx - big / 2)), int(round(cy - big / 2))
    reg = reader.read(x0, y0, big, big)
    c = (big - 1) / 2.0
    Rm = np.zeros((2, 3), np.float32); Rm[:, :2] = R
    Rm[:, 2] = np.array([c, c]) - R @ np.array([cx - x0, cy - y0])
    rot = cv2.warpAffine(reg, Rm, (big, big), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    o = (big - ps) // 2
    return cv2.resize(rot[o:o + ps, o:o + ps], (RS, RS), interpolation=cv2.INTER_AREA if ps > RS else cv2.INTER_LINEAR)
