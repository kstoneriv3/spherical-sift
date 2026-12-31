"""Spherical SIFT at all scales: the version that the paper compares with ordinary SIFT.

Scales, thresholds and patch are those of standard SIFT. Every step works on the sphere.
A keypoint is a local extremum of the difference of two blurs, over position and scale together.
The search does not depend on the pixel grid: grid samples only give the starting points.

find_peaks and describe do not know the sphere. They work on a "surface", which says how to move,
how to read a value and how to measure a gradient. Sphere is one. experiments/planes.py has the plane.
"""

from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial import KDTree

from . import core

LEVELS = 3  # scales per octave
OCTAVES = range(-1, 3)  # the first octave has twice the resolution of the image
SIGMA0 = 1.6 * 2 ** (1 / LEVELS)  # blur of level 0 in pixels of its octave
INPUT_BLUR = 0.5  # blur that the input is assumed to have, in pixels
CONTRAST = 0.02 / LEVELS * 255
EDGE = 10  # largest ratio of the two spatial curvatures

ORIENTATION_GRID = core.grid(19, 0.5)
ORIENTATION_GRID = ORIENTATION_GRID[(ORIENTATION_GRID**2).sum(1) <= 4.5**2 + 1e-6]
DESCRIPTOR_GRID = core.grid(30, 0.5)


class Peaks(NamedTuple):
    """Keypoints, strongest first."""

    position: np.ndarray  # rays on the sphere, pixels in the plane
    sigma: np.ndarray  # the smaller of the two blurs, in pixels of the input
    strength: np.ndarray  # absolute difference of the two blurs
    octave: np.ndarray  # octave and level of the blurred image that the descriptor uses
    level: np.ndarray

    def take(self, rows):
        return Peaks(*(x[rows] for x in self))


class Sphere:
    """Blurred versions of a panorama, blurred on the sphere. Positions are unit rays."""

    def __init__(self, image):
        try:
            from ducc0 import sht  # ty: ignore[unresolved-import]
        except ImportError as e:
            raise RuntimeError(f"The search at all scales needs the package ducc0 (GPL): {core.EXTRA}") from e

        self.sht = sht
        self.height = h = image.shape[0]
        self.unit = np.pi / h  # distance of two positions that are one pixel apart at the equator
        self.cache = {}
        # Double the image as standard SIFT does. New samples lie on the old ones and half way between them.
        image = image.astype(float)
        double = np.zeros((2 * h + 1, 4 * h))
        double[1::2, ::2] = image
        double[1::2, 1::2] = (image + np.roll(image, -1, 1)) / 2
        double[2:-1:2] = (double[1:-2:2] + double[3::2]) / 2
        double[0], double[-1] = image[0].mean(), image[-1].mean()
        self.harmonics = sht.analysis_2d(map=double[None], geometry="CC", spin=0, lmax=2 * h - 1)
        self.degree = np.concatenate([np.arange(m, 2 * h) for m in range(2 * h)])
        self.order = np.repeat(np.arange(2 * h), np.arange(2 * h, 0, -1))

    def level(self, octave, level):
        """The panorama with a blur of SIGMA0 * 2**(level / LEVELS) pixels of this octave."""
        if (octave, level) not in self.cache:
            h = round(self.height / 2.0**octave)
            sigma = SIGMA0 * 2 ** (level / LEVELS + octave)
            power = (sigma**2 - INPUT_BLUR**2) * self.unit**2 / 2
            top = min(h, 2 * self.height) - 1
            keep = (self.degree <= top) & (self.order <= top)
            n, m = self.degree[keep], self.order[keep]
            # The transform starts each grid at the same longitude, but the first pixel center is half a pixel in.
            shift = np.pi / (2 * h) - np.pi / (2 * self.height)
            self.cache[octave, level] = self.sht.synthesis_2d(
                alm=self.harmonics[:, keep] * np.exp(-n * (n + 1) * power + 1j * m * shift),
                geometry="F1",
                spin=0,
                lmax=top,
                ntheta=h,
                nphi=2 * h,
            )[0].astype("f")
        return self.cache[octave, level]

    def move(self, p, right, down):
        """Follow a great circle, by pixels of the input along the east and south axes at p."""
        east, south = core.frame(p)
        length = np.hypot(right, down) * self.unit
        step = (right[..., None] * east + down[..., None] * south) * self.unit
        q = p * np.cos(length)[..., None] + step * np.sinc(length / np.pi)[..., None]
        return q / np.linalg.norm(q, axis=-1, keepdims=True)

    shift = move

    def difference(self, octave, level):
        return self.level(octave, level) - self.level(octave, level - 1)

    def spline(self, octave, level):
        """Coefficients that interpolate the difference between pixels."""
        if ("spline", octave, level) not in self.cache:
            padded = core.pad(self.difference(octave, level), 5).astype(float)
            self.cache["spline", octave, level] = spline_filter(padded)
        return self.cache["spline", octave, level]

    def read(self, spline, p, octave):
        """Spline value at p. In double precision, unlike core.lookup, because the search ends at tiny steps."""
        w = spline.shape[1] - 10
        x = np.arctan2(p[..., 0], p[..., 2]) * (w / (2 * np.pi)) + w / 2 + 4.5
        y = np.arctan2(p[..., 1], np.hypot(p[..., 0], p[..., 2])) * (w / (2 * np.pi)) + w / 4 + 4.5
        return map_coordinates(spline, [y, x], prefilter=False, mode="nearest")

    def candidates(self, octave, level, scales=True):
        """Pixels that can be an extremum: a cheap test before the one at equal angles in neighbors."""
        d = self.difference(octave, level)
        a = core.pad(d)
        others = [a[:-2, 1:-1], a[2:, 1:-1]]
        if scales:
            others += [self.difference(octave, level - 1), self.difference(octave, level + 1)]
        ok = abs(d) >= 0.8 * CONTRAST
        for b in others:
            ok &= np.where(d > 0, d >= b - 1e-4, d <= b + 1e-4)
        y, x = np.where(ok)
        return core.rays(np.column_stack((x, y)), d.shape[1])

    def neighbors(self, octave, level, p):
        """Values around p: three scales, and steps of one pixel south and east. Shape (n, 3, 3, 3)."""
        down, right = np.repeat([-1.0, 0, 1], 3) * 2.0**octave, np.tile([-1.0, 0, 1], 3) * 2.0**octave
        q = self.move(p[:, None], right[None], down[None])
        values = [self.read(self.spline(octave, level + i), q, octave) for i in (-1, 0, 1)]
        return np.stack(values, 1).reshape(-1, 3, 3, 3)

    def field(self, octave, level):
        return core.field_at(self.level(octave, level))

    def gradients(self, field, p, octave, size, angle, offsets):
        """Length and direction of the transported gradients, relative to angle, at offsets in units of size."""
        p = p[:, None].astype("f")
        east, south = core.frame(p)
        c, s = np.cos(angle).astype("f")[:, None, None], np.sin(angle).astype("f")[:, None, None]
        steps = offsets * (size * self.unit)[:, None, None].astype("f")
        return core.gradients(field, p, c * east + s * south, c * south - s * east, steps)


class Response:
    """Difference of two blurs as a smooth function of position and scale.

    Scale is counted in levels z = 0 ... 13, three per octave. Splines interpolate between pixels and levels."""

    COUNT = LEVELS * len(OCTAVES) + 2
    LOW, HIGH = 0.5, COUNT - 1.5  # range of z in which keypoints are kept
    STEP = 2e-3  # step of the numerical derivatives, in units of the blur
    # Center, right, left, down, up and the four diagonals.
    STENCIL = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)], float)
    WEIGHTS = CubicSpline(np.arange(COUNT), np.eye(COUNT))

    def __init__(self, surface):
        self.surface = surface
        self.splines = []
        for z in range(self.COUNT):
            k = max(0, -(-(z - LEVELS - 1) // LEVELS))
            octave = OCTAVES[0] + k
            self.splines.append((surface.spline(octave, z - LEVELS * k), octave))

    @staticmethod
    def sigma(z):
        """Blur in pixels of the input."""
        return SIGMA0 * 2 ** ((z - 1) / LEVELS + OCTAVES[0])

    def read(self, p):
        return np.stack([self.surface.read(spline, p, octave) for spline, octave in self.splines], -1)

    def value(self, p, z):
        return (self.read(p) * self.WEIGHTS(z)).sum(-1)

    def derivatives(self, p, z):
        """Value, gradient and second derivatives. Position in units of the blur, scale in levels."""
        h = self.STEP
        step = h * self.sigma(z)
        values = self.read(np.stack([self.surface.move(p, x * step, y * step) for x, y in self.STENCIL], 1))
        v, dz, dzz = (np.einsum("nkg,ng->kn", values, self.WEIGHTS(z, order)) for order in range(3))
        gradient = np.stack(((v[1] - v[2]) / (2 * h), (v[3] - v[4]) / (2 * h), dz[0]), 1)
        xx, yy = (v[1] + v[2] - 2 * v[0]) / h**2, (v[3] + v[4] - 2 * v[0]) / h**2
        xy = (v[5] + v[6] - v[7] - v[8]) / (4 * h * h)
        xz, yz = (dz[1] - dz[2]) / (2 * h), (dz[3] - dz[4]) / (2 * h)
        second = np.stack((xx, xy, xz, xy, yy, yz, xz, yz, dzz[0]), 1).reshape(-1, 3, 3)
        return v[0], gradient, second


def starting_points(surface):
    """Samples that are larger, or smaller, than their 26 neighbors in position and scale."""
    positions, scales = [], []
    for octave in OCTAVES:
        for level in range(1, LEVELS + 1):
            p = surface.candidates(octave, level)
            p = p[is_extremum(surface.neighbors(octave, level, p))] if len(p) else p
            positions.append(p)
            scales.append(np.full(len(p), float(LEVELS * (octave - OCTAVES[0]) + level)))
    return np.concatenate(positions).astype(float), np.concatenate(scales)


def is_extremum(values):
    values = values.reshape(len(values), -1)
    middle = values.shape[1] // 2
    sign = np.sign(values[:, middle])
    return values[:, middle] * sign > (np.delete(values, middle, 1) * sign[:, None]).max(1)


def climb(response, p, z, sign, end=1e-6, limit=60):
    """Newton's method from each start to a maximum of sign * response.

    All curvatures get the sign of a maximum, so that every step leads upwards. A step that does not is halved.
    A climb has ended when its step is below end. Returns positions, scales and which climbs ended."""
    p, z = p.copy(), z.copy()
    ended = np.zeros(len(p), bool)
    reach = np.full(len(p), 0.5)
    live = np.arange(len(p))
    for _ in range(limit):
        if not len(live):
            break
        value, gradient, second = response.derivatives(p[live], z[live])
        value, gradient = value * sign[live], gradient * sign[live, None]
        curvature, axes = np.linalg.eigh(second * sign[live, None, None])
        curvature = np.maximum(abs(curvature), 1e-3 * abs(curvature).max(1, keepdims=True) + 1e-9)
        step = np.einsum("nij,nj,nkj,nk->ni", axes, 1 / curvature, axes, gradient)
        size = np.linalg.norm(step, axis=1)
        step *= np.minimum(1, reach[live] / np.maximum(size, 1e-12))[:, None]
        sigma = response.sigma(z[live])
        q, y = response.surface.move(p[live], step[:, 0] * sigma, step[:, 1] * sigma), z[live] + step[:, 2]

        outside = (y < response.LOW - 0.5) | (y > response.HIGH + 0.5)
        up = response.value(q, y.clip(0, response.COUNT - 1)) * sign[live] >= value - 1e-9
        small = size < end
        go = (up | small) & ~outside
        p[live[go]], z[live[go]] = q[go], y[go]
        reach[live] = np.where(up, np.minimum(0.5, reach[live] * 2), np.minimum(size, reach[live]) / 2)
        ended[live[small & ~outside]] = True
        live = live[~small & ~outside]
    return p, z, ended


def distinct(p, z, sigma, unit, tolerance=1e-3):
    """Climbs that end at the same extremum give one keypoint. The tolerance is far above the end of a climb."""
    keep = np.ones(len(p), bool)
    if len(p) > 1:
        a, b = KDTree(p).query_pairs(tolerance * sigma.max() * unit, output_type="ndarray").T
        same = np.linalg.norm(p[a] - p[b], axis=1) < tolerance * sigma[a] * unit
        same &= abs(z[a] - z[b]) < tolerance
        keep[np.maximum(a, b)[same]] = False
    return keep


def find_peaks(surface):
    """All keypoints of a surface."""
    response = Response(surface)
    p, z = starting_points(surface)
    if len(p):
        sign = np.sign(response.value(p, z))
        p, z, ended = climb(response, p, z, sign)
        value, _, second = response.derivatives(p, z.clip(0, response.COUNT - 1))
        det = second[:, 0, 0] * second[:, 1, 1] - second[:, 0, 1] ** 2
        trace = second[:, 0, 0] + second[:, 1, 1]
        keep = ended & (z >= response.LOW) & (z <= response.HIGH) & (value * sign > CONTRAST)
        keep &= np.linalg.eigvalsh(second * sign[:, None, None])[:, 2] < 0
        keep &= (det > 0) & (trace**2 * EDGE < (EDGE + 1) ** 2 * det)
        p, z, value = p[keep], z[keep], abs(value[keep])
        keep = distinct(p, z, response.sigma(z), surface.unit)
        p, z, value = p[keep], z[keep], value[keep]
    else:
        value = np.empty(0)
    octave, level = np.divmod(np.rint(z).astype(int).clip(1, response.COUNT - 2) - 1, LEVELS)
    peaks = Peaks(p, response.sigma(z), value, octave + OCTAVES[0], level)
    return peaks.take(np.argsort(-value, kind="stable"))


def orientation_from_sum(length, angle):
    """Third modification: the direction of the weighted sum of the gradients. One per keypoint."""
    weight = np.exp(-(ORIENTATION_GRID**2).sum(1) / (2 * 1.5**2))
    return np.arange(len(length)), np.angle((length * weight * np.exp(1j * angle)).sum(1))


def describe(surface, peaks, orient=orientation_from_sum):
    """RootSIFT descriptors. Returns the keypoint of each descriptor, its orientation and the descriptors.

    orient maps gradient lengths and angles, one row per keypoint, to pairs of row and orientation."""
    owners, angles, descriptors = [np.empty(0, int)], [np.empty(0)], [np.empty((0, 128), "f")]
    weight = np.exp(-(DESCRIPTOR_GRID**2).sum(1) / (2 * 6**2))
    for octave, level in np.unique(np.column_stack((peaks.octave, peaks.level)), axis=0).tolist():
        rows = np.flatnonzero((peaks.octave == octave) & (peaks.level == level))
        field = surface.field(octave, level)
        for part in np.array_split(rows, len(rows) // 256 + 1):
            p, size = peaks.position[part], peaks.sigma[part]
            i, theta = orient(*surface.gradients(field, p, octave, size, np.zeros(len(p)), ORIENTATION_GRID))
            length, angle = surface.gradients(field, p[i], octave, size[i], theta, DESCRIPTOR_GRID)
            owners.append(part[i])
            angles.append(theta)
            descriptors.append(core.histogram(DESCRIPTOR_GRID, length * weight, angle, 1.5))
    owner = np.concatenate(owners)
    order = np.argsort(owner, kind="stable")
    return owner[order], np.concatenate(angles)[order], np.concatenate(descriptors)[order]


def extract_multiscale(image, budget=800):
    """Spherical SIFT at all scales, as in the paper. Runs in Python only and needs the extra "reference".

    Input is a uint8 grayscale equirectangular image, width twice its height. Returns a Features tuple.
    Its sizes are the scales at which the response of a blob is largest, 2**(1/6) times Peaks.sigma."""
    core.check(image, budget, 1.0, 1, None)
    sphere = Sphere(image)
    peaks = find_peaks(sphere).take(slice(budget))
    _, angles, descriptors = describe(sphere, peaks)
    w = image.shape[1]
    xy = (core.lookup(peaks.position, w) - 2).reshape(-1, 2)
    return core.Features(xy, peaks.position, peaks.sigma * 2 ** (1 / 6), angles, peaks.strength, descriptors)
