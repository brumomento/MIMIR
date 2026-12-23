"""Optional VALIS 1.2 ordered-series baseline. Use a separate CPU environment."""
import argparse
from pathlib import Path
import numpy as np
from .grids import grid_for


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("organ", choices=["prostate", "liver", "crc1"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    folder = a.out / a.organ
    thumbs = folder / "renders"
    if a.prepare:
        import cv2
        from mimir.io import scaled
        from .stacks import images

        ids, imgs = images(a.root, a.organ, None)
        thumbs.mkdir(exist_ok=True, parents=True)
        for s, im in zip(ids, imgs):
            rgb, _, _ = scaled(im, um_per_px=2.0)
            if not cv2.imwrite(str(thumbs / f"{a.organ}_{s}.png"), rgb[:, :, ::-1]):
                raise IOError(s)
        return
    from valis import registration

    files = sorted(thumbs.glob("*.png"))
    if len(files) != {"prostate": 260, "liver": 47, "crc1": 22}[a.organ]:
        p.error("First run with --prepare")
    grid, _, _, _, anchor = grid_for(a.organ, padded=False)
    scale = (0.325 if a.organ == "crc1" else 0.46) / 2
    try:
        reg = registration.Valis(
            str(thumbs),
            str(folder / "run"),
            img_list=list(map(str, files)),
            imgs_ordered=True,
            image_type="brightfield",
        )
        rigid, nonrigid, _ = reg.register()
        if rigid is None or nonrigid is None:
            raise RuntimeError("VALIS registration failed")
        slides = {
            f.stem.split("_")[-1]: next(
                sl for name, sl in reg.slide_dict.items() if name.endswith(f.stem)
            )
            for f in files
        }
        maps = {}
        for s, slide in slides.items():
            q = slides[anchor].warp_xy_from_to(
                grid * scale, slide, src_pt_level=0, dst_slide_level=0, non_rigid=True
            )
            maps[s + "_nonrigid"] = (np.asarray(q, float) / scale).astype("f")
        np.savez(folder / "volume_maps.npz", **maps)
    finally:
        registration.kill_jvm()


if __name__ == "__main__":
    main()
