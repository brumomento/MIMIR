"""UNI quadrant tokens: every 114 um tile is resized to 224 px (~0.51 um/px, UNI's input scale) whatever the scanner, and UNI's
14 x 14 patch tokens are mean-pooled per 7 x 7 quadrant -> 4 descriptors per tile at a 57 um pitch (cells TL, TR, BL, BR at
(0.25|0.75, 0.25|0.75) of the tile). bf16 autocast on GPU. Tokens are stored as float16, as in training.

UNI (https://huggingface.co/MahmoodLab/UNI) is gated: request access on its page and log in (`huggingface-cli login`) before
the first run, or pass the path of a local copy of its weights (pytorch_model.bin).
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image as PILImage

from .io import read_patch

TILE_UM = 114.08                                                       # = 248 px x 0.46 um = 351 px x 0.325 um
QUAD_OFFSETS = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))   # (x, y) fractions of the tile, TL TR BL BR
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tile_px(um_per_px):
    """tile side in level-0 px of an image with this pixel size."""
    return max(8, int(round(TILE_UM / um_per_px)))


def load_uni(ckpt=None, device="cuda"):
    """UNI ViT-L/16 from the Hugging Face Hub (ckpt None) or from a local pytorch_model.bin -> (model, transform)."""
    import timm
    from torchvision import transforms
    if ckpt is None:
        model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
    else:
        model = timm.create_model("vit_large_patch16_224", init_values=1e-5, num_classes=0, dynamic_img_size=True)
        model.load_state_dict(torch.load(str(ckpt), map_location="cpu", weights_only=True), strict=True)
    model.eval().to(device)
    tf = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return model, tf


@torch.inference_mode()
def uni_quad(patches, uni, tf, device, bs=128, threads=8):
    """list of 224 x 224 x 3 uint8 -> [n, 4, 1024] float32 (cpu)."""
    pool = ThreadPoolExecutor(threads)
    prep = lambda chunk: torch.stack(list(pool.map(lambda p: tf(PILImage.fromarray(p)), chunk)))
    chunks = [patches[i:i + bs] for i in range(0, len(patches), bs)]; out = []
    nxt = pool.submit(prep, chunks[0]) if chunks else None
    gpu = str(device).startswith("cuda")
    for j in range(len(chunks)):
        x = nxt.result().to(device, non_blocking=True)
        if j + 1 < len(chunks):
            nxt = pool.submit(prep, chunks[j + 1])                # preprocess the next batch while the GPU runs
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            t = uni.forward_features(x)[:, getattr(uni, "num_prefix_tokens", 1):]
            q = t.reshape(len(x), 14, 14, -1).reshape(len(x), 2, 7, 2, 7, -1).mean((2, 4)).reshape(len(x), 4, -1)
        out.append(q.float().cpu())
    pool.shutdown()
    return torch.cat(out) if out else torch.zeros(0, 4, 1024)


def embed_tiles(reader, tl, ps, uni, tf, device, idx=None, A=None, threads=12):
    """quadrant tokens of the tiles tl[idx] (top-left corners in the FIXED image's level-0 px) read from `reader`.
    A (2x3, moving -> fixed) reads a moving image through the pre-registration: tile centre c of the fixed grid is read at
    A^-1 c and rotated into the fixed orientation. -> float16 [len(tl), 4, 1024]; tiles outside idx stay zero."""
    import cv2
    idx = np.arange(len(tl)) if idx is None else idx
    if A is None:
        M, R = np.array([[1.0, 0, 0], [0, 1.0, 0]]), np.eye(2)
    else:
        M, R = cv2.invertAffineTransform(np.asarray(A, np.float64)), np.asarray(A, np.float64)[:, :2]
    with ThreadPoolExecutor(threads) as ex:
        P = list(ex.map(lambda c: read_patch(reader, c, M, R, ps), tl[idx] + ps / 2))
    F = uni_quad(P, uni, tf, device)
    out = torch.zeros((len(tl), 4, F.shape[-1]), dtype=torch.float16); out[torch.as_tensor(idx)] = F.half()
    return out
