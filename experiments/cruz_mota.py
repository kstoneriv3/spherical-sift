"""The method of Cruz-Mota et al.: their program SIFTS 1.1, run in Octave. Install it with sifts/get.sh.

The blur on the sphere comes from ducc0, because the toolbox that SIFTS uses is no longer maintained."""

import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from methods import Description
from scenes import WIDTH, rays
from scipy.io import loadmat, savemat

from spherical_sift import core

HERE = Path(__file__).parent
SIFTS = HERE / "data" / "SIFTS_v1.1"
OCTAVE = os.environ.get("OCTAVE", "octave")
NAMES = [f"{k & 1}{k >> 1 & 1}{k >> 2}" for k in range(8)] + ["centred"]


def root(d):
    return np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-12)).astype("f")


def octave(script, **data):
    if not SIFTS.exists():
        raise FileNotFoundError("SIFTS 1.1 is missing. Run sifts/get.sh first")
    with tempfile.TemporaryDirectory(dir=HERE / "data") as folder:
        file = str(Path(folder) / "x")
        savemat(file + ".in", data, appendmat=False)
        command = [OCTAVE, "-qf", str(HERE / "sifts" / script), str(SIFTS), file]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        return loadmat(file + ".out", appendmat=False)


def ablation(image):
    """The same 800 keypoints, found by our single-scale version, described with each combination of modifications."""
    blur = core.DESCRIPTOR_BLUR
    f = core.features_cpu(image, 800, (2.0,), blur, 256, None)
    data = octave(
        "ablation.m",
        image=core.Heat(image).blur(2.0 * blur).astype(float),
        xy=f.xy.astype(float),
        orientations=f.orientations[:, None],
    )
    names = {n: n if n == "centred" else "v" + n for n in NAMES}
    return {
        n: Description(f.directions, data[f"{m}_owner"][:, 0].astype(int) - 1, root(data[f"{m}_descriptors"]))
        for n, m in names.items()
    }


def detect(image, contrast=0.02 / 4):
    """The whole program on a doubled image, with a quarter of its contrast threshold."""
    x = np.concatenate((image[:, -8:], image, image[:, :8]), 1).astype(float)
    x = cv2.resize(x, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)[:, 16:-16]
    x = (x - x.min()) / np.ptp(x)
    octaves = 5
    images, sigmas = np.empty((octaves, 6), object), np.empty((octaves, 6))
    present = 1.0  # blur of the first image of an octave, in its own pixels
    for o in range(octaves):
        heat = core.Heat(x)
        for j in range(6):
            sigma = 3 * 2 ** ((j - 1) / 3)
            sigmas[o, j] = sigma * np.pi / len(x)
            images[o, j] = x if j == 0 and o else heat.blur(max(0, sigma**2 - present**2) ** 0.5).astype(float)
        x = images[o, 3][1::2, 1::2]
        present = 3 * 2 ** (-1 / 3)
    data = octave("detect.m", images=images, sigmas=sigmas, first=-1.0, contrast=contrast)
    k = data["keypoints"]
    _, first, keypoint = np.unique(k[:, 0], return_index=True, return_inverse=True)
    order = np.argsort(-k[first, 4], kind="stable")
    owner = np.argsort(order)[keypoint.ravel()]
    xy = k[first[order]][:, [2, 1]] - 1 + 0.25  # the first pixel of the doubled image starts a quarter pixel earlier
    rows = np.argsort(owner, kind="stable")
    return Description(rays(xy, WIDTH).astype("f"), owner[rows], root(data["descriptors"][rows]))
