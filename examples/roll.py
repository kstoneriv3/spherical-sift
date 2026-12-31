"""Measure mutual RootSIFT recovery against a known roll. Supply 2:1 images."""

import argparse

import cv2 as cv
import numpy as np

from spherical_sift import extract, rays


def planar(im):
    k, d = cv.SIFT_create(contrastThreshold=0.02).detectAndCompute(im, None)
    order = np.argsort([-p.response for p in k], kind="stable")[:800]
    if not k:
        return np.empty((0, 2)), np.empty((0, 128), "f")
    d = d[order]
    return np.array([k[i].pt for i in order]), np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-12))


def rotation(degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], "f")


def warp(im, R):
    h, w = im.shape
    grid = rays(np.indices((h, w))[::-1].reshape(2, -1).T, w).astype("f")
    x, y, z = (grid @ R).T
    uv = (
        np.stack([np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))], 1) * (w / (2 * np.pi))
        + np.array([w / 2 - 0.5, h / 2 - 0.5], "f")
    ).astype("f")
    uv[:, 1] = uv[:, 1].clip(0, h - 1)
    return cv.remap(im, uv.reshape(h, w, 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)


def evaluate(a, b, R, w):
    def nn(x, y):
        d, j = cv.batchDistance(x, y, cv.CV_32F, K=2, normType=cv.NORM_L2)
        return np.where(d[:, 0] < 0.8 * d[:, 1], j[:, 0], -1)

    p, x = a
    q, y = b
    true = rays(p, w) @ R.T
    good = np.zeros(len(x), bool)
    if min(len(x), len(y)) >= 2:
        j = nn(x, y)
        good = (
            (j >= 0)
            & (nn(y, x)[j] == np.arange(len(x)))
            & (np.linalg.norm(true - rays(q, w)[j], axis=1) < 2 * np.sin(np.deg2rad(0.25)))
        )
    pole = abs(true[:, 1]) >= np.sin(np.deg2rad(75))
    return np.array([good.sum(), len(x), good[pole].sum(), pole.sum()])


def run(paths, device="cpu"):
    cv.setNumThreads(1)

    def spherical(im):
        return extract(im, device=device)

    total = np.zeros((2, 4), int)
    for path in paths:
        im = cv.imread(path, 0)
        if im is None or im.shape[1] != im.shape[0] * 2:
            raise ValueError(f"Expected a 2:1 image at {path}")
        im = cv.resize(im, (1024, 512), interpolation=cv.INTER_AREA)
        for i, method in enumerate([planar, spherical]):
            a = method(im)
            for angle in [30, 60, 90]:
                R = rotation(angle)
                total[i] += evaluate(a, method(warp(im, R)), R, 1024)
    for name, (good, n, pg, pn) in zip(["Ordinary", "Spherical"], total):
        print(f"{name:10} all {good}/{n}   near poles {pg}/{pn}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--device", choices=["cpu", "cuda", "python"], default="cpu")
    args = parser.parse_args()
    run(args.images, args.device)
