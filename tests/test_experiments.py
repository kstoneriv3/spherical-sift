import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import matching  # noqa: E402
import methods  # noqa: E402
import planes  # noqa: E402
from scenes import UPRIGHT  # noqa: E402

HAS_DUCC = importlib.util.find_spec("ducc0") is not None


class EmptyPictureTest(unittest.TestCase):
    """A picture without texture gives no keypoints, with every search."""

    image = np.full((512, 1024), 90, "B")

    def check(self, x):
        self.assertEqual((x.rays.shape, len(x.owner), x.descriptors.shape), ((0, 3), 0, (0, 128)))
        self.assertEqual(matching.score(x, x, UPRIGHT["center"], UPRIGHT["center"]).shape, (0, 4))

    def test_plane(self):
        for search in (methods.ms.find_peaks, methods.earlier_search, methods.one_size_search):
            for layout in (planes.Copies(1), planes.polyhedron_views(6)):
                self.check(methods.in_plane(self.image, layout, search, doubles=False))

    @unittest.skipUnless(HAS_DUCC, "needs ducc0")
    def test_sphere(self):
        for search in (methods.ms.find_peaks, methods.earlier_search, methods.one_size_search):
            self.check(methods.on_sphere(self.image, search, doubles=False)[0])


if __name__ == "__main__":
    unittest.main()
