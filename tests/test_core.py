"""Fast CPU tests (no UNI, no GPU): model output, transforms, the stack prior and the tissue mask."""
import cv2
import numpy as np
import pytest
import torch
from PIL import Image as PILImage

from mimir import Image, Transform
from mimir.io import load_rgb
from mimir.model import MIMIR as Head
from mimir.stack import reconstruct
from mimir.tissue import tissue_mask
from mimir.transform import Link


def _section(path, shift=(0, 0), size=400):
    """synthetic H&E-like section: a pink blob with dark spots, shifted by `shift` px."""
    rng = np.random.default_rng(0)
    im = np.full((size, size, 3), 245, np.uint8)
    c = (size // 2 + shift[0], size // 2 + shift[1])
    cv2.ellipse(im, c, (120, 90), 20, 0, 360, (200, 140, 190), -1)
    for _ in range(300):
        x, y = rng.integers(-100, 100, 2)
        cv2.circle(im, (c[0] + int(x), c[1] + int(y)), 2, (90, 40, 120), -1)
    cv2.imwrite(str(path), im[..., ::-1])
    return path


def test_head_output_is_bounded_and_smooth():
    torch.manual_seed(0)
    m = Head(feature_dim=32, hidden_dim=32, num_layers=2, heads=2, n_control=4, bspline_grid=16, max_disp=0.1).eval()
    f = torch.randn(2, 40, 32); c = torch.rand(2, 40, 2) * 2 - 1
    with torch.no_grad():
        u = m(f, f.clone(), c, c.clone())
    assert u.shape == (2, 2, 16, 16)
    assert u.abs().max() <= 0.1 + 1e-6


def test_transform_save_load_and_inverse(tmp_path):
    th = np.deg2rad(3.0)
    A = np.array([[np.cos(th), -np.sin(th), 12.0], [np.sin(th), np.cos(th), -7.0]])
    yy, xx = np.meshgrid(np.linspace(-1, 1, 32), np.linspace(-1, 1, 32), indexing="ij")
    field = 0.01 * np.stack([np.sin(np.pi * yy), np.cos(np.pi * xx)])
    T = Transform(Link(A, field, center=[200.0, 200.0], half=150.0))
    T.save(tmp_path / "t.npz"); T2 = Transform.load(tmp_path / "t.npz")
    p = np.random.default_rng(1).uniform(100, 300, (50, 2))
    assert np.allclose(T(p), T2(p))
    assert np.abs(T.inverse(T(p)) - p).max() < 1e-3


def test_stack_prior_keeps_rigid_motion(tmp_path):
    shifts = [(0, 0), (6, -4), (10, -9), (15, -12), (21, -15)]
    imgs = [Image(_section(tmp_path / f"s{k}.png", s), um_per_px=10.0) for k, s in enumerate(shifts)]
    # link k maps section k+1 -> section k: a pure translation by the difference of the shifts
    links = [Transform(Link(np.array([[1.0, 0, shifts[k][0] - shifts[k + 1][0]], [0, 1.0, shifts[k][1] - shifts[k + 1][1]]])))
             for k in range(len(imgs) - 1)]
    plain = reconstruct(imgs, links, prior=False, grid_um=40.0, margin_um=200.0)
    prior = reconstruct(imgs, links, prior=True, grid_um=40.0, margin_um=200.0)
    assert np.abs(prior.maps - plain.maps).max() < 1e-6          # translations have no curvature: the prior leaves them
    g = prior.grid_points()[::7]
    for k in range(len(imgs)):
        assert np.abs(prior.from_section(k, prior.to_section(k, g)) - g).max() < 1e-6
    V = prior.volume(um_per_px=20.0)
    assert V.shape[0] == len(imgs) and V.dtype == np.uint8


def test_tissue_mask_finds_the_section(tmp_path):
    rgb = cv2.imread(str(_section(tmp_path / "s.png")))[..., ::-1]
    m = tissue_mask(rgb)
    assert m[200, 200] and not m[10, 10]
    assert 0.1 < m.mean() < 0.5


def test_checkpoint_resolution(tmp_path):
    """Both main and nested checkpoints resolve without contacting the Hub."""
    import os
    from unittest.mock import patch
    from mimir.model import resolve

    repo = os.environ.get("MIMIR_HF_REPO", "rkinakhuc3m/mimir")
    with patch("huggingface_hub.hf_hub_download") as download:
        assert resolve(tmp_path) == (tmp_path / "config.json", tmp_path / "model.safetensors")
        download.assert_not_called()
        for name in ("mimir_stable", "mimir_stable_crossstain", "ablation/final_recipe_seed1"):
            download.side_effect = [str(tmp_path / f) for f in ("config.json", "model.safetensors")]
            assert resolve(name) == resolve(tmp_path)
            assert [c.args for c in download.call_args_list] == [
                (repo, f"{name}/config.json"), (repo, f"{name}/model.safetensors")
            ]
            download.reset_mock()


@pytest.mark.parametrize("compression", ["tiff_lzw", "jpeg"])
def test_compressed_rgb_tiff(tmp_path, compression):
    path = tmp_path / "section.tif"
    rgb = np.full((64, 96, 3), (190, 110, 150), dtype=np.uint8)
    rgb[:, :48] = (80, 40, 100)
    PILImage.fromarray(rgb).save(path, compression=compression)
    result = load_rgb(path)
    assert result.dtype == np.uint8
    np.testing.assert_allclose(result, rgb, rtol=0, atol=3 if compression == "jpeg" else 0)
