"""Published anchor lattices in level-zero pixels."""
import numpy as np


def grid_for(dataset, padded=True):
    # CRC1 coordinates were saved at single precision. These step sizes
    # reproduce each rounded sample of the two published axes exactly.
    if dataset == "crc1":
        x = (
            (-3077.553351144694 + np.arange(920) * 61.55446056849126)
            .astype("f")
            .astype(float)
        )
        y = (
            (-4316.241227041058 + np.arange(1024) * 61.55446057505784)
            .astype("f")
            .astype(float)
        )
        h = x[1] - x[0]
        anchor = "053"
    else:
        x0, y0, h, w, n, anchor = {
            "prostate": (
                -184.5264945652175,
                -588.3525815217391,
                45.903532608695656,
                188,
                384,
                "131",
            ),
            "liver": (
                936.7425271739132,
                1029.7860054347823,
                23.050271739130437,
                610,
                768,
                "024",
            ),
        }[dataset]
        pad = 40 if padded and dataset == "prostate" else 0
        x = x0 + h * np.arange(-pad, w + pad)
        y = y0 + h * np.arange(-pad, n + pad)
    return np.stack(np.meshgrid(x, y), -1).reshape(-1, 2), len(y), len(x), h, anchor
