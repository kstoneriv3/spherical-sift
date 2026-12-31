"""SIFT without the sphere: on the panorama itself, on rotated copies of it, or on perspective views.

Plane offers the same methods as spherical_sift.multiscale.Sphere, so both use the same search and descriptor."""

from functools import lru_cache
from itertools import combinations, product

import cv2
import numpy as np
from scenes import HEIGHT, WIDTH, pixels, rays
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from spherical_sift.multiscale import CONTRAST, INPUT_BLUR, LEVELS, OCTAVES, SIGMA0, Peaks

FOCAL = HEIGHT / np.pi  # views have the resolution of the panorama's equator at their center


def blur(a, sigma):
    """Gaussian blur as in VLFeat: cut at 4 sigma, border repeated."""
    r = max(1, int(np.ceil(4 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return cv2.sepFilter2D(a, cv2.CV_32F, k, k, borderType=cv2.BORDER_REPLICATE)


class Plane:
    """Blurred versions of a picture. Positions are pixels, the center of the first one is 0."""

    unit = 1

    def __init__(self, image):
        image = image.astype("f")
        h, w = image.shape
        double = np.zeros((2 * h, 2 * w), "f")
        double[::2, ::2] = image
        double[::2, 1:-1:2] = (image[:, 1:] + image[:, :-1]) / 2
        double[::2, -1] = image[:, -1]
        double[1:-1:2] = (double[:-2:2] + double[2::2]) / 2
        double[-1] = double[-2]
        self.double = double
        self.levels, self.splines = {}, {}

        def total(level):
            return SIGMA0 * 2 ** (level / LEVELS)

        for octave in OCTAVES:
            if octave == OCTAVES[0]:
                a = blur(double, np.sqrt(total(-1) ** 2 - (2 * INPUT_BLUR) ** 2))
            else:
                a = self.levels[octave - 1, LEVELS - 1][::2, ::2]
            self.levels[octave, -1] = a
            for level in range(LEVELS + 2):
                a = blur(a, np.sqrt(total(level) ** 2 - total(level - 1) ** 2))
                self.levels[octave, level] = a

    def difference(self, octave, level):
        return self.levels[octave, level] - self.levels[octave, level - 1]

    def spline(self, octave, level):
        if (octave, level) not in self.splines:
            padded = np.pad(self.difference(octave, level), 5, mode="edge").astype(float)
            self.splines[octave, level] = spline_filter(padded)
        return self.splines[octave, level]

    def read(self, spline, p, octave):
        xy = p / 2.0**octave + 5
        return map_coordinates(spline, [xy[..., 1], xy[..., 0]], prefilter=False, mode="nearest")

    def move(self, p, right, down):
        return p + np.stack((right, down), -1)

    def shift(self, p, right, down):
        """Move by whole pixels of an octave, but not onto the border."""
        octave = np.log2(np.maximum(abs(right), abs(down)).max())
        h, w = self.levels[int(octave), -1].shape
        q = self.move(p, right, down)
        limit = np.array([w - 2, h - 2]) * 2.0**octave
        return np.where((q < 2.0**octave) | (q > limit), p, q)

    def candidates(self, octave, level, scales=True):
        """Pixels larger, or smaller, than their eight neighbors."""
        d = self.difference(octave, level)
        ring = np.ones((3, 3), "B")
        ring[1, 1] = 0
        ok = np.where(d > 0, d > cv2.dilate(d, ring), d < cv2.erode(d, ring)) & (abs(d) >= np.float32(0.8 * CONTRAST))
        y, x = np.where(ok[1:-1, 1:-1])
        return (np.column_stack((x, y)) + 1) * 2.0**octave

    def neighbors(self, octave, level, p):
        x, y = np.rint(p / 2.0**octave).astype(int).T
        stack = np.array([self.difference(octave, level + i) for i in (-1, 0, 1)])
        dz, dy, dx = np.indices((3, 3, 3)) - 1
        return stack[1 + dz, y[:, None, None, None] + dy, x[:, None, None, None] + dx].astype(float)

    def field(self, octave, level):
        """Gradients, with a border of zeros: nothing outside the picture counts."""
        total = SIGMA0 * 2 ** (level / LEVELS)
        if octave == OCTAVES[0]:
            a = blur(self.double, np.sqrt(total**2 - (2 * INPUT_BLUR) ** 2))
        else:
            a = blur(self.levels[octave - 1, -1], np.sqrt((2 * total) ** 2 - 1.6**2))[::2, ::2]
        a = np.pad(a, 1, mode="edge")
        return np.stack((a[1:-1, 2:] - a[1:-1, :-2], a[2:, 1:-1] - a[:-2, 1:-1]), -1).astype("f") / 2

    def gradients(self, field, p, octave, size, angle, offsets):
        """Length and direction of the gradients, relative to angle, at offsets in units of size."""
        c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
        xy, steps = p / 2.0**octave, offsets * (size / 2.0**octave)[:, None, None]
        x = (xy[:, :1] + c * steps[..., 0] - s * steps[..., 1]).astype("f")
        y = (xy[:, 1:] + s * steps[..., 0] + c * steps[..., 1]).astype("f")
        gx, gy = np.moveaxis(
            cv2.remap(field, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0), -1, 0
        )
        return np.hypot(gx, gy), np.arctan2(c * gy - s * gx, c * gx + s * gy)


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Copies:
    """The panorama rotated about its forward axis in equal steps. One copy is the panorama itself.

    offset: rotate all copies by an extra half step. wrap: columns repeated beyond the left and right edges."""

    def __init__(self, count, offset=False, wrap=0):
        self.offset, self.wrap = offset / 2, wrap
        angles = (np.arange(count) + self.offset) * 180 / count
        self.rotations = Rotation.from_euler("z", angles[:, None], degrees=True).as_matrix()
        self.stretch = 90 / count  # largest distance in degrees of a used point from a middle row

    def map(self, view):
        grid = rays(np.indices((HEIGHT, WIDTH))[::-1].reshape(2, -1).T, WIDTH).astype("f")
        return pixels(grid.reshape(HEIGHT, WIDTH, 3) @ self.rotations[view], WIDTH)

    def draw(self, image, view):
        if not np.array_equal(self.rotations[view], np.eye(3)):
            image = cv2.remap(image, cached_map(self, view), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        return np.pad(image, ((0, 0), (self.wrap, self.wrap)), mode="wrap")

    def unproject(self, view, xy):
        """Rays, and which points to keep: a wrapped column counts once."""
        x = xy[:, 0] - self.wrap
        inside = (x >= -0.5) & (x < WIDTH - 0.5) if self.wrap else np.ones(len(x), bool)
        return rays(xy - [self.wrap, 0], WIDTH) @ self.rotations[view], inside

    def owner(self, v):
        """The copy whose middle row is nearest."""
        n = len(self.rotations)
        return (-np.floor(np.arctan2(v[:, 1], v[:, 0]) * n / np.pi + self.offset + 0.5)).astype(int) % n


class Views:
    """Perspective views. rotations: one per view, with the rows right, down and forward."""

    def __init__(self, rotations, side, stretch=None):
        self.rotations, self.side, self.stretch = rotations, side, stretch

    def map(self, view):
        xy = np.indices((self.side, self.side))[::-1].reshape(2, -1).T
        v = np.column_stack(((xy + 0.5 - self.side / 2) / FOCAL, np.ones(len(xy))))
        return pixels(v.reshape(self.side, self.side, 3) @ self.rotations[view], WIDTH)

    def draw(self, image, view):
        return cv2.remap(image, cached_map(self, view), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def unproject(self, view, xy):
        v = np.column_stack(((xy + 0.5 - self.side / 2) / FOCAL, np.ones(len(xy))))
        return normalize(v) @ self.rotations[view], np.ones(len(xy), bool)

    def owner(self, v):
        """The view whose center is nearest."""
        return (v @ self.rotations[:, 2].T).argmax(1)


@lru_cache(64)
def cached_map(layout, view):
    return layout.map(view)


def colmap_views():
    """The 12 views of COLMAP's example for panoramas: 90 degrees wide, in three rows of four."""
    angles = [(pitch, -90 * i - 45 * (pitch < 0)) for pitch in (35, 0, -35) for i in range(4)]
    return Views(Rotation.from_euler("XY", angles, degrees=True).as_matrix(), 326)


def polyhedron_views(count):
    """6 cube faces, or views centered on an icosahedron (12) whose edges are split once (42) or twice (162)."""
    if count == 6:
        centers = np.vstack((np.eye(3), -np.eye(3)))
    else:
        golden = (1 + np.sqrt(5)) / 2
        centers = normalize(
            np.array([np.roll([0, i, j * golden], k) for k in range(3) for i, j in product([-1, 1], repeat=2)])
        )
        while len(centers) < count:
            faces = ConvexHull(centers).simplices
            edges = sorted({tuple(sorted(e)) for face in faces for e in combinations(face, 2)})
            centers = np.vstack((centers, normalize(centers[edges].mean(1))))
    up = np.tile([0.0, -1, 0], (count, 1))
    up[abs(centers[:, 1]) > 0.999] = [0, 0, 1]
    right = normalize(np.cross(centers, up))
    rotations = np.stack((right, np.cross(centers, right), centers), 1)
    angle = np.arccos(-ConvexHull(centers).equations[:, 3]).max()  # from a center to the farthest point it owns
    half = FOCAL if count == 6 else FOCAL * np.tan(angle)
    return Views(rotations, 2 * (int(np.ceil(half)) + 24), np.rad2deg(angle))


def find(image, layout, search):
    """Search every picture of a layout. Returns the planes, the keypoints, their pictures and their rays."""
    planes, found, views, directions = [], [], [], []
    for view in range(len(layout.rotations)):
        plane = Plane(layout.draw(image, view))
        peaks = search(plane)
        v, inside = layout.unproject(view, peaks.position)
        keep = inside & (layout.owner(v) == view)
        planes.append(plane)
        found.append(peaks.take(keep))
        views.append(np.full(keep.sum(), view))
        directions.append(v[keep])
        plane.splines.clear()
    peaks = Peaks(*map(np.concatenate, zip(*found)))
    order = np.argsort(-peaks.strength, kind="stable")
    return planes, peaks.take(order), np.concatenate(views)[order], np.concatenate(directions)[order]
