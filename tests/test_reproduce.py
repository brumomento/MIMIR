"""Small deterministic tests without data or checkpoints."""
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from reproduce.anhir import metrics, um_per_px
from reproduce.crc import ncc
from reproduce.metrics import anisotropy, fidelity, inverse_points, line_dev
from reproduce.grids import grid_for


def test_paper_lattices():
    g, H, W, h, a = grid_for("prostate")
    raw = grid_for("prostate", False)[0]
    assert (H, W, a) == (464, 268, "131")
    np.testing.assert_array_equal(
        g.reshape(H, W, 2)[40:-40, 40:-40].reshape(-1, 2), raw
    )
    assert grid_for("crc1")[1:3] == (1024, 920)
    assert grid_for("liver")[1:3] == (768, 610)


def test_local_inverse_and_outside():
    rng = np.random.default_rng(42)
    g = rng.normal(size=(500, 2))
    m = g + 0.03 * np.sin(g * 5)
    pts = np.vstack((g[:20], [100, 100]))
    np.testing.assert_allclose(
        inverse_points(m, g, pts),
        LinearNDInterpolator(m, g)(pts),
        atol=1e-10,
        equal_nan=True,
    )


def test_shape_and_straightness():
    rng = np.random.default_rng(42)
    j = rng.normal(size=(100, 2, 2))
    sv = np.linalg.svd(j, compute_uv=False)
    np.testing.assert_allclose(anisotropy(j), sv[:, 0] / sv[:, 1])
    g = np.stack(np.meshgrid(np.arange(12.0), np.arange(12.0)), -1).reshape(-1, 2)
    mask = np.ones(len(g), bool)
    maps = [g, g * [2.0, 1.0] + 5, g + 10]
    f = fidelity(maps, g, [mask] * 3, 12, 12, 1, 0)
    np.testing.assert_allclose([f["aniso"], f["link_aniso"], f["folds_max"]], [1, 1, 0])
    np.testing.assert_allclose(line_dev(g[:10]), 0, atol=1e-10)


def test_public_metrics():
    p = np.arange(20.0)
    assert ncc(p, p + 1, np.ones(20, bool)) == 1
    assert um_per_px("COAD_01/scale-25pc/HE.jpg") == 1.872
    r = metrics(
        [np.array([1.0, 3.0]), np.array([6.0])],
        [10, 20],
        [np.array([2.0, 2.0]), np.array([7.0])],
    )
    np.testing.assert_allclose(
        [r["MMrTRE"], r["AMxrTRE"], r["robustness"]], [0.25, 0.3, 0.75]
    )
