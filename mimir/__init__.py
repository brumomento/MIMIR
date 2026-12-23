"""MIMIR: Multiple Instance Microscopy Image Registration.

A registration head on the frozen pathology foundation model UNI: whole-slide images as sets of 57 um tissue tokens, matched
by cross-attention, aligned by a smooth B-spline field; trained only on synthetic warps of single slides.

    from mimir import Image, MIMIR, preregister
    fixed, moving = Image("a.svs"), Image("b.svs")       # pixel size from the files, or Image(path, um_per_px=0.5)
    A = preregister(fixed, moving)["A"]                 # NGF bounded affine, moving -> fixed
    T, info = MIMIR().register(fixed, moving, A)        # symmetric by default
    pts_in_fixed = T(pts_in_moving)                     # level-0 px; T.inverse(...) the other way

Stacks: MIMIR().register_stack(images, As), then mimir.stack.reconstruct(images, links) for the volume with the stack prior.
"""
from .io import Image
from .prereg import preregister
from .register import MIMIR, to_anchor
from .stack import Stack, reconstruct
from .transform import Transform
from .warp import overlay, warp_pair

__version__ = "1.0.0"
__all__ = ["Image", "preregister", "MIMIR", "to_anchor", "Transform", "Stack", "reconstruct", "warp_pair", "overlay"]
