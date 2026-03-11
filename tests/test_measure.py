import unittest

import numpy as np

from psf_fitting import measure_image_width


def _make_gaussian_field(size: int, sigma: float, n_sources: int = 24, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = rng.normal(1000.0, 2.0, size=(size, size))
    yy, xx = np.indices((size, size), dtype=np.float64)
    for _ in range(n_sources):
        y0 = rng.uniform(40.0, size - 40.0)
        x0 = rng.uniform(40.0, size - 40.0)
        amp = rng.uniform(250.0, 500.0)
        image += amp * np.exp(-0.5 * (((yy - y0) / sigma) ** 2 + ((xx - x0) / sigma) ** 2))
    return image


def _make_donut_field(size: int, ring_radius: float, ring_sigma: float = 1.4, n_sources: int = 24, seed: int = 9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = rng.normal(1000.0, 2.0, size=(size, size))
    yy, xx = np.indices((size, size), dtype=np.float64)
    for _ in range(n_sources):
        y0 = rng.uniform(50.0, size - 50.0)
        x0 = rng.uniform(50.0, size - 50.0)
        amp = rng.uniform(150.0, 320.0)
        r = np.sqrt((yy - y0) ** 2 + (xx - x0) ** 2)
        image += amp * np.exp(-0.5 * ((r - ring_radius) / ring_sigma) ** 2)
    return image


class TestPSFMetric(unittest.TestCase):
    def test_gaussian_converges_to_fwhm(self) -> None:
        sigma = 1.7
        true_fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma
        image = _make_gaussian_field(size=256, sigma=sigma)
        result = measure_image_width(image, max_sources=100)
        self.assertTrue(np.isfinite(result.width))
        self.assertGreaterEqual(result.n_sources, 8)
        self.assertLess(abs(result.width - true_fwhm), 0.8)

    def test_metric_increases_with_defocus(self) -> None:
        focused = _make_gaussian_field(size=256, sigma=1.6)
        mini = _make_donut_field(size=256, ring_radius=3.5)
        big = _make_donut_field(size=256, ring_radius=8.0)

        focused_w = measure_image_width(focused, max_sources=100).width
        mini_w = measure_image_width(mini, max_sources=100).width
        big_w = measure_image_width(big, max_sources=100).width

        self.assertTrue(np.isfinite(focused_w))
        self.assertTrue(np.isfinite(mini_w))
        self.assertTrue(np.isfinite(big_w))
        self.assertLess(focused_w, mini_w)
        self.assertLess(mini_w, big_w)


if __name__ == "__main__":
    unittest.main()
