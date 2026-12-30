"""The compiled CPU code against the Python reference. Skipped without a C++ compiler or ducc0."""

import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from spherical_sift import extract, extract_batch, native

try:
    READY = bool(native.library())
except native.NoCompiler:
    READY = False


def rounds_positions():
    """OpenCV 4 rounds sample positions to 1/32 pixel, as native.cpp does. OpenCV 5 does not."""
    ramp = np.tile(np.arange(8, dtype="f"), (8, 1))
    at = np.full((1, 1), 3 + 1 / 128, "f")
    return cv2.remap(ramp, at, at, cv2.INTER_LINEAR)[0, 0] == 3


def picture():
    image = cv2.imread(str(Path(__file__).parents[1] / "docs/buildings.png"), 0)
    return cv2.resize(image, (1024, 512), interpolation=cv2.INTER_AREA)


@unittest.skipUnless(READY and find_spec("ducc0"), "needs a C++ compiler and the extra: reference")
class Native(unittest.TestCase):
    def compare(self, image, **settings):
        a, b = (extract_batch([image], device=d, **settings)[0] for d in ("python", "cpu"))
        self.assertEqual(len(a.xy), len(b.xy))
        np.testing.assert_allclose(b.xy, a.xy, atol=1e-3)
        np.testing.assert_array_equal(b.sizes, a.sizes)
        np.testing.assert_allclose(b.strengths, a.strengths, atol=1e-3)
        drift = np.linalg.norm(a.descriptors - b.descriptors, axis=1)
        limit, share = (0.02, 0.995) if rounds_positions() else (0.05, 0.98)
        self.assertGreater((drift < limit).mean(), share)
        turn = np.angle(np.exp(1j * (a.orientations - b.orientations)))
        self.assertGreater((abs(turn) < limit).mean(), share)

    def test_default(self):
        self.compare(picture())

    def test_mask_and_sizes(self):
        mask = np.zeros((512, 1024), np.uint8)
        mask[60:480, 100:] = 7
        self.compare(picture(), masks=[mask])
        self.compare(picture(), sizes=(2.0, 3.0), budget=5000)
        self.compare(picture(), sizes="five", budget=2000, masks=[mask])
        self.assertEqual(len(extract(picture(), mask=np.zeros_like(mask))[0]), 0)

    def test_heights(self):
        for h in (16, 18, 34, 98, 170, 210):  # 98 and 34 also have prime factors 7 and 17
            self.compare(cv2.resize(picture(), (2 * h, h), interpolation=cv2.INTER_AREA))

    def test_threads_change_nothing(self):
        images = [picture(), picture()[::-1].copy(), np.zeros((512, 1024), np.uint8), picture()[:, ::-1].copy()]
        out = []
        for n in ("1", "2", "7"):
            with mock.patch.dict(os.environ, SPHERICAL_SIFT_THREADS=n):
                out.append(extract_batch(images))
        for other in out[1:]:
            for a, b in zip(out[0], other):
                for p, q in zip(a, b):
                    np.testing.assert_array_equal(p, q)


class Missing(unittest.TestCase):
    def test_no_compiler(self):
        native.library.cache_clear()
        self.addCleanup(native.library.cache_clear)
        with mock.patch.dict(os.environ, CXX="no-such-compiler"), self.assertRaises(RuntimeError) as seen:
            extract(picture())
        for part in ("no-such-compiler", "Install a C++ compiler", "[reference]", "device='python'"):
            self.assertIn(part, str(seen.exception))

    def test_no_reference(self):
        with mock.patch.dict(sys.modules, ducc0=None), self.assertRaisesRegex(RuntimeError, "ducc0"):
            extract(picture(), device="python")

    @unittest.skipUnless(READY, "needs a C++ compiler")
    def test_default_does_not_need_the_reference(self):
        with mock.patch.dict(sys.modules, ducc0=None):
            self.assertEqual(len(extract(picture())[0]), 800)
