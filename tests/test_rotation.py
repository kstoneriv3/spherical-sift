"""Camera rotation, poles, seam, sizes and the command line, all on the CPU."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from spherical_sift import extract, extract_batch, rays
from spherical_sift.__main__ import main

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from roll import evaluate, planar, rotation, warp  # noqa: E402


def spots(centers, h=256):
    """Round Gaussian spots of 2.2 pixels at the given directions, on gray."""
    v = rays(np.indices((h, 2 * h))[::-1].reshape(2, -1).T, 2 * h)
    c = np.asarray(centers, float)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    angle = np.arccos((v @ c.T).clip(-1, 1)) * h / np.pi
    return (60 + 150 * np.exp(-0.5 * (angle / 2.2) ** 2).sum(1)).round().astype("B").reshape(h, -1), c


class Rotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        image = cv2.imread(str(ROOT / "docs/buildings.png"), 0)
        cls.image = cv2.resize(image, (1024, 512), interpolation=cv2.INTER_AREA)
        cls.source = extract(cls.image)

    def test_spots_at_poles_and_seam(self):
        image, centers = spots([[0, 1, 0.02], [0.01, -1, 0], [0.001, 0.1, -1], [-1, 0.3, 0.2], [0, 0, 1]])
        found = extract_batch([image], budget=5)[0]
        nearest = (found.directions @ centers.T).max(0)
        self.assertLess(np.degrees(np.arccos(nearest.clip(-1, 1))).max(), 0.1)

    def test_seam(self):
        """A turn by whole pixels moves every point and changes no descriptor."""
        shift = 300
        xy, d = extract(np.roll(self.image, shift, 1))
        turned = (self.source[0] + [shift, 0] + 0.5) % [1024, 512] - 0.5
        a, b = rays(turned, 1024), rays(xy, 1024)
        best = (a @ b.T).argmax(1)
        close = np.linalg.norm(a - b[best], axis=1) < 1e-4
        self.assertGreater(close.mean(), 0.99)
        drift = np.linalg.norm(self.source[1] - d[best], axis=1)[close]
        self.assertGreater((drift < 0.05).mean(), 0.99)

    def test_roll(self):
        """The figure of the README: 34 of 34 near the poles, none of 42 for planar SIFT."""
        R = rotation(60)
        rolled = warp(self.image, R)
        good, count, polar_good, polar = evaluate(self.source, extract(rolled), R, 1024)
        self.assertGreater(good / count, 0.9)
        self.assertGreaterEqual(polar, 25)
        self.assertGreaterEqual(polar_good / polar, 0.9)
        flat = evaluate(planar(self.image), planar(rolled), R, 1024)
        self.assertLess(flat[2] / flat[3], 0.1)

    def test_pitch(self):
        a = np.deg2rad(90)
        R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], "f")
        good, count, polar_good, polar = evaluate(self.source, extract(warp(self.image, R)), R, 1024)
        self.assertGreater(good / count, 0.9)
        self.assertGreaterEqual(polar_good, 0.85 * polar)

    def test_orientation_turns_with_the_camera(self):
        """Near the forward direction a roll adds its angle to every orientation."""
        R = rotation(30)
        a, b = extract_batch([self.image, warp(self.image, R)])
        v = a.directions @ R.T
        best = (v @ b.directions.T).argmax(1)
        ok = (np.linalg.norm(v - b.directions[best], axis=1) < 0.003) & (v[:, 2] > 0.97)
        turn = np.angle(np.exp(1j * (b.orientations[best] - a.orientations - np.deg2rad(30))))[ok]
        self.assertGreater(ok.sum(), 5)
        self.assertLess(np.median(abs(turn)), 0.1)


class Sizes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = np.random.default_rng(5).integers(0, 256, (128, 256), dtype="B")

    def test_one_size_equals_base(self):
        for a, b in zip(extract(self.image, base=3.0), extract(self.image, sizes=[3.0])):
            np.testing.assert_array_equal(a, b)

    def test_several(self):
        f = extract_batch([self.image], sizes="five", budget=400)[0]
        self.assertGreater(len(set(f.sizes)), 2)
        self.assertTrue((np.diff(f.strengths) <= 0).all())
        np.testing.assert_allclose(np.linalg.norm(f.descriptors, axis=1), 1, atol=1e-5)
        gap = np.linalg.norm(f.directions[:, None] - f.directions[None], axis=2)
        other = f.sizes[:, None] != f.sizes[None]
        self.assertGreater(gap[other].min(), 0.99 * np.pi / 128)

    def test_bad_input(self):
        for kw in (dict(sizes="six"), dict(sizes=[]), dict(sizes=[2, 2]), dict(sizes=[-1]), dict(device="tpu")):
            with self.assertRaises(ValueError):
                extract(self.image, **kw)
        with self.assertRaises(ValueError):
            extract_batch([self.image, self.image[:64, :128]])
        self.assertEqual(extract_batch([]), [])


class CommandLine(unittest.TestCase):
    def test_one_picture(self):
        with tempfile.TemporaryDirectory() as d:
            out = f"{d}/f.npz"
            main([str(ROOT / "docs/buildings.png"), out, "--budget", "50"])
            with np.load(out) as f:
                self.assertEqual(f["descriptors"].shape, (50, 128))
                self.assertEqual(int(f["width"]), 1024)
