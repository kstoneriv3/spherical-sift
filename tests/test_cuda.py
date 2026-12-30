"""CUDA against the Python reference. Skipped without a GPU, PyTorch, nvcc and ducc0."""

import unittest
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

from spherical_sift import extract, extract_batch
from spherical_sift.core import Heat

try:
    import torch

    from spherical_sift.cuda import compiler

    READY = torch.cuda.is_available() and bool(compiler()) and bool(find_spec("ducc0"))
except (ImportError, RuntimeError):
    READY = False


@unittest.skipUnless(READY, "needs a GPU, PyTorch with CUDA, nvcc and the extra: reference")
class Cuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        image = cv2.imread(str(Path(__file__).parents[1] / "docs/buildings.png"), 0)
        cls.image = cv2.resize(image, (1024, 512), interpolation=cv2.INTER_AREA)

    def compare(self, a, b, places=1e-3):
        self.assertEqual(len(a.xy), len(b.xy))
        same = np.linalg.norm(a.directions - b.directions, axis=1) < 1e-4
        self.assertGreater(same.mean(), 0.995)
        drift = np.linalg.norm(a.descriptors - b.descriptors, axis=1)[same]
        self.assertGreater((drift < 0.05).mean(), 0.99)
        turn = np.angle(np.exp(1j * (a.orientations - b.orientations)))[same]
        self.assertGreater((abs(turn) < 0.05).mean(), 0.98)
        np.testing.assert_allclose(a.strengths[same], b.strengths[same], atol=places)

    def test_blur(self):
        from spherical_sift.cuda import extractor

        for h in (96, 170, 512):
            image = cv2.resize(self.image, (2 * h, h), interpolation=cv2.INTER_AREA)
            got = extractor(h).blurs(torch.from_numpy(image[None]).cuda(), [1.5, 3.0]).cpu().numpy()
            for blurred, sigma in zip(got[:, 0], (1.5, 3.0)):
                np.testing.assert_allclose(blurred, Heat(image).blur(sigma), atol=1e-3)

    def test_default(self):
        self.compare(*(extract_batch([self.image], device=d)[0] for d in ("python", "cuda")))

    def test_mask_sizes_height(self):
        mask = np.zeros_like(self.image)
        mask[60:480] = 1
        for kw in (dict(masks=[mask]), dict(sizes=(2.0, 3.0)), dict(sizes="five", budget=2000)):
            self.compare(*(extract_batch([self.image], device=d, **kw)[0] for d in ("python", "cuda")))
        small = cv2.resize(self.image, (340, 170), interpolation=cv2.INTER_AREA)
        self.compare(*(extract_batch([small], device=d)[0] for d in ("python", "cuda")))

    def test_batch(self):
        flat = np.zeros_like(self.image)
        together = extract_batch([self.image, flat, self.image[::-1].copy()], device="cuda")
        self.assertEqual(len(together[1].xy), 0)
        for f, image in ((together[0], self.image), (together[2], self.image[::-1].copy())):
            xy, d = extract(image, device="cuda")
            np.testing.assert_allclose(f.xy, xy, atol=1e-4)
            np.testing.assert_allclose(f.descriptors, d, atol=1e-3)
