"""All methods of the comparisons. Each returns Description: the keypoints of a picture and their descriptors."""

from typing import NamedTuple

import numpy as np
from planes import find
from scenes import HEIGHT
from scipy.spatial import KDTree

from spherical_sift import multiscale as ms
from spherical_sift.multiscale import CONTRAST, EDGE, LEVELS, OCTAVES, ORIENTATION_GRID, SIGMA0, Peaks

BUDGET = 800


class Description(NamedTuple):
    rays: np.ndarray  # one per keypoint, strongest first
    owner: np.ndarray  # keypoint of each descriptor, ascending
    descriptors: np.ndarray


def quadratic_fit(values, scales):
    """Fit of standard SIFT to 3 x 3 x 3 values. Offset (right, down, scale), value at the peak and edge score."""
    c = values
    g = np.stack((c[:, 1, 1, 2] - c[:, 1, 1, 0], c[:, 1, 2, 1] - c[:, 1, 0, 1], c[:, 2, 1, 1] - c[:, 0, 1, 1]), 1) / 2
    h = np.empty((len(c), 3, 3))
    h[:, 0, 0] = c[:, 1, 1, 2] + c[:, 1, 1, 0] - 2 * c[:, 1, 1, 1]
    h[:, 1, 1] = c[:, 1, 2, 1] + c[:, 1, 0, 1] - 2 * c[:, 1, 1, 1]
    h[:, 2, 2] = c[:, 2, 1, 1] + c[:, 0, 1, 1] - 2 * c[:, 1, 1, 1]
    h[:, 0, 1] = h[:, 1, 0] = (c[:, 1, 2, 2] + c[:, 1, 0, 0] - c[:, 1, 0, 2] - c[:, 1, 2, 0]) / 4
    h[:, 0, 2] = h[:, 2, 0] = (c[:, 2, 1, 2] + c[:, 0, 1, 0] - c[:, 2, 1, 0] - c[:, 0, 1, 2]) / 4
    h[:, 1, 2] = h[:, 2, 1] = (c[:, 2, 2, 1] + c[:, 0, 0, 1] - c[:, 2, 0, 1] - c[:, 0, 2, 1]) / 4
    if not scales:
        h[:, 2], h[:, :, 2], g[:, 2] = 0, 0, 0
        h[:, 2, 2] = 1
    offset = -(np.linalg.pinv(h) @ g[:, :, None])[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        edge = (h[:, 0, 0] + h[:, 1, 1]) ** 2 / (h[:, 0, 0] * h[:, 1, 1] - h[:, 0, 1] ** 2)
    return offset, c[:, 1, 1, 1] + (g * offset).sum(1) / 2, edge


def earlier_search(surface, scales=True):
    """The search of standard SIFT: extrema among the neighbors, placed by a quadratic fit.

    scales=False looks for blobs of one size: extrema over position only, in one level (sigma = 1.6 pixels)."""
    found = []
    for octave, i in [(o, i) for o in OCTAVES for i in range(1, LEVELS + 1)] if scales else [(-1, LEVELS)]:
        p = surface.candidates(octave, i, scales)
        if len(p):
            values = surface.neighbors(octave, i, p)
            p = p[ms.is_extremum(values if scales else values[:, 1:2])]
        if not len(p):
            none = np.empty(0)
            found.append(Peaks(p, none, none, none.astype(int), none.astype(int)))
            continue
        offset, value, edge = quadratic_fit(surface.neighbors(octave, i, p), scales)
        for _ in range(4):  # go to the next pixel if the peak lies nearer to it
            step = np.where(abs(offset[:, :2]) > 0.6, np.sign(offset[:, :2]), 0)
            go = np.flatnonzero(step.any(1) & np.isfinite(step).all(1))
            if not len(go):
                break
            p[go] = surface.shift(p[go], *(step[go].T * 2.0**octave))
            offset[go], value[go], edge[go] = quadratic_fit(surface.neighbors(octave, i, p[go]), scales)
        offset = np.where(np.isfinite(offset), offset.clip(-9, 9), 9)
        level = i - 1 + offset[:, 2]
        keep = (abs(value) > CONTRAST) & (edge >= 0) & (edge < (EDGE + 1) ** 2 / EDGE)
        keep &= (abs(offset) < 1.5).all(1) & (level >= -1) & (level <= LEVELS + 1)
        p = surface.move(p, offset[:, 0] * 2.0**octave, offset[:, 1] * 2.0**octave)
        sigma = SIGMA0 * 2 ** (level / LEVELS + octave)
        same = np.ones(len(p), int)
        found.append(Peaks(p, sigma, abs(value), octave * same, (i - 1) * same).take(keep))
    peaks = Peaks(*map(np.concatenate, zip(*found)))
    return peaks.take(np.argsort(-peaks.strength, kind="stable"))


def one_size_search(surface):
    return earlier_search(surface, scales=False)


def orientation_from_histogram(length, angle):
    """COLMAP's rule: up to two peaks of a smoothed histogram of 36 directions, each above 80% of the highest."""
    n = len(length)
    weight = length * np.exp(-(ORIENTATION_GRID**2).sum(1) / (2 * 1.5**2))
    x = angle % (2 * np.pi) * 18 / np.pi - 0.5
    b = np.floor(x).astype(int)
    row = 36 * np.arange(n)[:, None]
    h = sum(
        np.bincount((row + (b + j) % 36).ravel(), (weight * share).ravel(), 36 * n)
        for j, share in ((0, 1 - x + b), (1, x - b))
    ).reshape(-1, 36)
    for _ in range(6):
        h = (np.roll(h, 1, 1) + h + np.roll(h, -1, 1)) / 3
    left, right = np.roll(h, 1, 1), np.roll(h, -1, 1)
    peak = (h > left) & (h > right) & (h > 0.8 * h.max(1, keepdims=True))
    rank = np.argsort(np.argsort(-np.where(peak, h, -1), 1, kind="stable"), 1)
    i, j = np.where(peak & (rank < 2))
    offset = -0.5 * (right - left)[i, j] / (right + left - 2 * h)[i, j]
    return i, (j + offset + 0.5) * np.pi / 18


def remove_doubles(peaks, directions):
    """For the earlier search: of two keypoints of one level closer than half a pixel, the stronger stays."""
    keep = np.ones(len(directions), bool)
    for octave, level in set(zip(peaks.octave.tolist(), peaks.level.tolist())):
        rows = np.flatnonzero((peaks.octave == octave) & (peaks.level == level))
        near = 0.5 * 2.0**octave * np.pi / HEIGHT
        keep[rows[KDTree(directions[rows]).query_pairs(near, output_type="ndarray")[:, 1]]] = False
    return np.flatnonzero(keep)


def on_sphere(image, search=ms.find_peaks, doubles=True, orientations=(ms.orientation_from_sum,)):
    """Our method. Returns one Description for each rule for the orientation."""
    sphere = ms.Sphere(image)
    peaks = search(sphere)
    rows = slice(BUDGET) if doubles else remove_doubles(peaks, peaks.position)[:BUDGET]
    peaks = peaks.take(rows)
    return [Description(peaks.position, *ms.describe(sphere, peaks, rule)[::2]) for rule in orientations]


def in_plane(image, layout, search=ms.find_peaks, doubles=True, orient=ms.orientation_from_sum):
    """Ordinary SIFT on the pictures of a layout, see planes.py. The picture nearest to a keypoint keeps it."""
    planes, peaks, views, directions = find(image, layout, search)
    rows = np.arange(len(views)) if doubles else remove_doubles(peaks, directions)
    rows = rows[:BUDGET]
    peaks, views, directions = peaks.take(rows), views[rows], directions[rows]
    owners, descriptors = [np.empty(0, int)], [np.empty((0, 128), "f")]
    for view in np.unique(views):
        part = np.flatnonzero(views == view)
        owner, _, d = ms.describe(planes[view], peaks.take(part), orient)
        owners.append(part[owner])
        descriptors.append(d)
    owner = np.concatenate(owners)
    order = np.argsort(owner, kind="stable")
    return Description(directions, owner[order], np.concatenate(descriptors)[order])
