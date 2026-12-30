import unittest

import numpy as np

from spherical_sift import extract, rays
from spherical_sift.core import frame, gradients, grid, pad


class Extraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = np.random.default_rng(17).integers(0, 256, (96, 192), dtype="B")

    def test_mask(self):
        mask = np.zeros_like(self.image)
        xy, d = extract(self.image, mask=mask)
        self.assertEqual(xy.shape, (0, 2))
        self.assertEqual(d.shape, (0, 128))

    def test_invalid(self):
        for x in [self.image[:80], self.image.astype("f"), self.image[..., None]]:
            with self.assertRaises(ValueError):
                extract(x)

    def test_empty(self):
        for x, k in [(self.image, 0), (self.image * 0, 800)]:
            self.assertEqual(extract(x, k)[1].shape, (0, 128))

    def test_batch(self):
        a, b = extract(self.image, budget=30, batch=3)
        c, d = extract(self.image, budget=30)
        self.assertEqual(len(a), 30)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_allclose(b, d, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1, atol=1e-6)
        self.assertTrue((d >= 0).all())

    def test_angular_grid(self):
        xy = np.array([[95.5, 47.5], [143.5, 47.5]])
        np.testing.assert_allclose(rays(xy, 192), [[0, 0, 1], [1, 0, 0]], atol=1e-7)
        a = pad(self.image)
        np.testing.assert_array_equal(a[0, 1:-1], np.roll(self.image[0], 96))
        np.testing.assert_array_equal(a[1:-1, 0], self.image[:, -1])

    def test_constant_gradient_at_center(self):
        p = np.array([[[0, 0, 1]]], dtype="f")
        e, n = frame(p)
        field = np.zeros((100, 196, 3), "f")
        field[:, :, 0] = 1
        m, a = gradients(field, p, e, n, grid(1, 1))
        np.testing.assert_allclose(m, 1)
        np.testing.assert_allclose(a, 0)
