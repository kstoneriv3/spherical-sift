"""Matching and scoring. A match is correct within 0.5 degrees of the true position."""

import numpy as np
from methods import BUDGET
from scenes import true_rays
from scipy.spatial import KDTree

LIMIT = 2 * np.sin(np.deg2rad(0.5) / 2)
RATIO = 0.8


def latitude(v):
    return np.degrees(np.arcsin(abs(v[:, 1]).clip(0, 1)))


def keypoints_in_budget(x):
    """Number of keypoints, strongest first, whose descriptors fit into the budget."""
    counts = np.bincount(x.owner, minlength=len(x.rays))
    return int(np.searchsorted(counts.cumsum(), BUDGET, "right"))


def keypoint_distances(a, b, na, nb):
    """Distance of two keypoints: that of their closest descriptors. Without descriptors it is infinite."""
    da, ua, db, ub = (z for x, n in ((a, na), (b, nb)) for z in (x.descriptors[x.owner < n], x.owner[x.owner < n]))
    out = np.full((na, nb), np.inf, "f")
    if len(da) and len(db):
        d = np.sqrt(np.maximum(2 - 2 * da @ db.T, 0))
        rows, first = np.unique(ua, return_index=True)
        d = np.minimum.reduceat(d, first, 0)
        columns, first = np.unique(ub, return_index=True)
        out[np.ix_(rows, columns)] = np.minimum.reduceat(d, first, 1)
    return out


def match(distances):
    """Mutual nearest neighbors that pass the ratio test in both directions."""
    if min(distances.shape) < 2:
        return np.empty(0, int), np.empty(0, int)

    def nearest(d):
        best, second = np.partition(d, 1, axis=1)[:, :2].T
        return d.argmin(1), best < RATIO * second

    (j, good), (back, good_back) = nearest(distances), nearest(distances.T)
    i = np.flatnonzero((back[j] == np.arange(len(j))) & good & good_back[j])
    return i, j[i]


def score(a, b, first, second):
    """Match two pictures taken from the poses first and second.

    One row per keypoint of the first picture: latitude in both pictures, found again, matched correctly."""
    na, nb = keypoints_in_budget(a), keypoints_in_budget(b)
    i, j = match(keypoint_distances(a, b, na, nb))
    v, w = a.rays[:na].astype(float), b.rays[:nb].astype(float)
    true = true_rays(first, second, v)
    found = KDTree(w).query(true)[0] < LIMIT if nb else np.zeros(na, bool)
    correct = np.zeros(na, bool)
    correct[i[np.linalg.norm(true[i] - w[j], axis=1) < LIMIT]] = True
    return np.column_stack((latitude(v), latitude(true), found, correct)).astype("f")


def match_descriptors(a, b):
    """Rule of the ablation: compare single descriptors, then keep the closest pairs so that no keypoint repeats.

    The second nearest in the ratio test is the nearest descriptor of another keypoint."""
    d = np.sqrt(np.maximum(2 - 2 * a.descriptors.astype(float) @ b.descriptors.T.astype(float), 0))

    def nearest(d, owner):
        j = d.argmin(1)
        best = d[np.arange(len(d)), j]
        second = np.where(owner[None] != owner[j][:, None], d, np.inf).min(1)
        return j, best, best < RATIO * second

    j, best, good = nearest(d, b.owner)
    back, _, good_back = nearest(d.T, a.owner)
    i = np.flatnonzero((back[j] == np.arange(len(j))) & good & good_back[j])
    used_a, used_b, pairs = set(), set(), []
    for k in i[np.argsort(best[i], kind="stable")]:
        p, q = int(a.owner[k]), int(b.owner[j[k]])
        if p not in used_a and q not in used_b:
            used_a.add(p)
            used_b.add(q)
            pairs.append((p, q))
    return np.array(pairs, int).reshape(-1, 2).T
