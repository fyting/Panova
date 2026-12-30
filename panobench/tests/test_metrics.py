import numpy as np
import pytest
from panobench.metrics.seam import periodic_resize, seam
from panobench.metrics.statistics import diversity, frechet, panorama_is
from panobench.metrics.style import style_score
from panobench.projection import CAMERAS, coordinates, reduce_view, sample
from PIL import Image


def test_seam_scharr_and_rgb():
    black = Image.new("RGB", (1024, 512))
    assert seam(black) == {"cyclic_ds": 0, "rgb_l1": 0}
    black.paste("white", (512, 0, 1024, 512))
    scores = seam(black)
    assert scores["rgb_l1"] == 1
    assert scores["cyclic_ds"] == pytest.approx((510 * 16 + 2 * 13) / 512 / 0.1)
    pixels = np.random.default_rng(3).integers(0, 256, (72, 144, 3), dtype=np.uint8)
    shifted = periodic_resize(Image.fromarray(np.roll(pixels, 9, axis=1)), (96, 48))
    original = periodic_resize(Image.fromarray(pixels), (96, 48))
    np.testing.assert_array_equal(shifted, np.roll(original, 6, axis=1))


def test_wrap_poles_and_camera_geometry():
    assert [len(c.angles) for c in CAMERAS.values()] == [20, 8, 4]
    assert CAMERAS["horizon4"].size == (1024, 576)
    u, v = coordinates(90, (0, 0), (2048, 1024), (2, 2))
    assert u.mean() == pytest.approx(1023.5)
    assert v.mean() == pytest.approx(511.5)
    pixels = np.arange(8 * 16 * 3).reshape(8, 16, 3)
    view = sample(pixels, np.array([[-1, 0, 2]]), np.array([[0, -1, 8]]))
    np.testing.assert_allclose(view[0], pixels[[0, 0, 7], [15, 8, 10]], atol=1e-10)
    assert np.asarray(reduce_view(np.ones((32, 32, 3)) * 32, (16, 16))).min() == 32


def test_diversity_reduces_views_before_seeds():
    features = np.repeat(np.eye(4)[:, None, :], 20, axis=1)
    assert diversity(features) == 1
    assert diversity(np.ones_like(features)) == 0
    p = np.zeros((4, 20, 1000))
    p[:, :, :4] = features
    assert panorama_is(p) == pytest.approx(4)
    p[:] = p[0]
    assert panorama_is(p) == pytest.approx(1)
    with pytest.raises(ValueError):
        panorama_is(p[:, :19])
    with pytest.raises(ValueError):
        diversity(features[:3])


@pytest.mark.parametrize("dim", [3, 24])
def test_fid_keeps_all_views(dim):
    x = np.random.default_rng(42).normal(size=(2, 8, dim))
    assert frechet(x, x) == pytest.approx(0, abs=1e-9)
    assert frechet(x, x + 1) == pytest.approx(dim)
    assert frechet(x, 2 * x) == pytest.approx(
        (x**2).mean(axis=(0, 1)).sum() * 16 / 15 - (x.mean(axis=(0, 1)) ** 2).sum() / 15
    )
    with pytest.raises(ValueError):
        frechet(x[:, :7], x)


def test_style_requires_every_view_and_keeps_ties():
    assert style_score([0, 1, 0, 1]) == {
        "style_control": 60,
        "compliance": 1,
        "views": [0, 60, 0, 60],
        "best_yaws": [90, 270],
    }
    for invalid in ([2, 2, 2], [0, None, 2, 0], [2, 2, "N/A", 2]):
        with pytest.raises(ValueError):
            style_score(invalid)
