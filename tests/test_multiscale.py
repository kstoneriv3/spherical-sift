import importlib.util
import unittest

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from spherical_sift import extract_multiscale, rays
from spherical_sift.core import lookup

HAS_DUCC = importlib.util.find_spec("ducc0") is not None


def scene(rotation, height=128):
    """Smooth blobs on the sphere, drawn exactly after a rotation of the camera."""
    rng = np.random.default_rng(5)
    centers = rng.normal(size=(150, 3))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    width = rng.uniform(0.04, 0.12, 150)
    height_of_blob = rng.choice([-1, 1], 150) * rng.uniform(40, 90, 150)
    grid = rays(np.indices((height, 2 * height))[::-1].reshape(2, -1).T, 2 * height) @ rotation
    image = 128 + (np.exp((grid @ centers.T - 1) / width**2) * height_of_blob).sum(1)
    return image.clip(0, 255).round().astype("B").reshape(height, -1)


@unittest.skipUnless(HAS_DUCC, "needs ducc0")
class MultiscaleTest(unittest.TestCase):
    def test_rotation(self):
        r = Rotation.from_euler("zx", (75, 20), degrees=True).as_matrix()
        a, b = extract_multiscale(scene(np.eye(3))), extract_multiscale(scene(r))
        self.assertGreater(len(a.xy), 50)
        distance, j = KDTree(b.directions).query(a.directions @ r.T)
        found = distance < np.deg2rad(0.5)
        self.assertGreater(found.mean(), 0.9)
        same = (a.descriptors * b.descriptors[j]).sum(1)[found]
        self.assertGreater(np.median(same), 0.99)
        near_pole = abs((a.directions @ r.T)[:, 1]) > np.sin(np.deg2rad(60))
        self.assertGreater(found[near_pole].mean(), 0.8)

    def test_shapes(self):
        f = extract_multiscale(scene(np.eye(3)), budget=20)
        self.assertEqual(f.descriptors.shape, (20, 128))
        self.assertTrue(np.all(np.diff(f.strengths) <= 0))
        np.testing.assert_allclose(np.linalg.norm(f.descriptors, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(lookup(rays(f.xy, 256), 256) - 2, f.xy, atol=1e-3)

    def test_empty(self):
        f = extract_multiscale(np.full((64, 128), 90, "B"))
        self.assertEqual((f.xy.shape, f.descriptors.shape), ((0, 2), (0, 128)))


if __name__ == "__main__":
    unittest.main()
