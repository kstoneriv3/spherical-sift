"""Compare the compiled CPU code or the CUDA code with the Python reference, and time it.

    python benchmarks/compare.py PANORAMA.jpg ... --device cpu --threads 1 8 16 --out docs/a.json
    python benchmarks/compare.py PANORAMA.jpg ... --device cuda --out docs/cuda.json

Every panorama is resized to 1024 x 512 and gives 13 images: the original, rolls of 30, 60 and 90 degrees, and
nine views along a walk through a cube whose walls carry the panorama. One size, 800 points, 1024 x 512."""

import argparse
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np

from spherical_sift import extract, extract_batch, rays
from spherical_sift.core import Heat, dot, field_at, frame, gradients, grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from roll import evaluate, planar, rotation, warp  # noqa: E402

H, W = 512, 1024
ANGLES = 30, 60, 90


def room(image, z):
    """The panorama projected on a cube of side 10 from its center, seen from (5, 5, z)."""
    r = rays(np.indices((H, W))[::-1].reshape(2, -1).T, W)
    p = np.array([0, 0, z - 5.0])
    v = p + r * np.min((np.where(r >= 0, 5, -5) - p) / np.where(r == 0, 1e-30, r), 1, keepdims=True)
    lon, lat = np.arctan2(v[:, 0], v[:, 2]), np.arctan2(v[:, 1], np.hypot(v[:, 0], v[:, 2]))
    x, y = lon * W / (2 * np.pi) + W / 2 - 0.5, (lat * W / (2 * np.pi) + H / 2 - 0.5).clip(0, H - 1)
    maps = [q.reshape(H, W).astype("f") for q in (x, y)]
    return cv.remap(image, *maps, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)


def moments(image, xy):
    """Length of the vector sum behind each orientation, relative to the sum of lengths (0 to 1)."""
    p = rays(xy, W)[:, None].astype("f")
    e, n = frame(p)
    offsets = grid(19, 0.5)
    mag, a = gradients(field_at(Heat(image).blur(1.44)), p, e, n, np.float32(4 * np.pi / W) * offsets)
    mag = mag * np.exp(-0.5 * dot(offsets, offsets)[:, 0] / 1.5**2)
    return abs((mag * np.exp(1j * a)).sum(1)) / np.maximum(mag.sum(1), 1e-10)


def compare(images, device):
    """The device and the Python reference, row by row."""
    chord, drift, moment, counts, moved = [], [], [], [], 0
    for im in images:
        a, b = (extract_batch([im], device=d)[0] for d in ("python", device))
        counts.append([len(a.xy), len(b.xy)])
        n = min(counts[-1])
        c = np.linalg.norm(a.directions[:n] - b.directions[:n], axis=1)
        same = c < 1e-4
        moved += int((~same).sum())
        chord.append(c[same])
        drift.append(np.linalg.norm(a.descriptors[:n] - b.descriptors[:n], axis=1)[same])
        moment.append(moments(im, a.xy[:n])[same])
    chord, drift, moment = map(np.concatenate, (chord, drift, moment))
    weak, strong = moment < 0.01, moment >= 0.1
    return dict(
        images=len(images),
        counts_equal=all(m == n for m, n in counts),
        rows=len(drift),
        rows_at_another_place=moved,
        largest_ray_difference=float(chord.max()),
        descriptor_distance=dict(zip(("median", "99%", "largest"), np.percentile(drift, [50, 99, 100]).tolist())),
        weak_moment_over_005=[int((drift[weak] > 0.05).sum()), int(weak.sum())],
        strong_moment_over_005=[int((drift[strong] > 0.05).sum()), int(strong.sum())],
    )


def roll(originals, device):
    """Correct, all, correct near poles, all near poles, for each roll."""
    out = {}
    methods = {"planar": planar}
    for d in ("python", device):
        methods[d] = partial(extract, device=d)
    for name, method in methods.items():
        rows = np.zeros((len(originals), len(ANGLES), 4), int)
        for i, im in enumerate(originals):
            a = method(im)
            for j, angle in enumerate(ANGLES):
                R = rotation(angle)
                rows[i, j] = evaluate(a, method(warp(im, R)), R, W)
        out[name] = dict(total=rows.sum((0, 1)).tolist(), by_image_and_angle=rows.tolist())
    return out


def rate(images, batch, trials=7, **settings):
    """Panoramas per second from grayscale arrays in main memory to features in main memory."""
    speeds = []
    for _ in range(trials + 1):
        start = time.perf_counter()
        for i in range(0, len(images), batch):
            extract_batch(images[i : i + batch], **settings)
        speeds.append(len(images) / (time.perf_counter() - start))
    q = speeds[1:]  # the first pass warms up
    return dict(median=float(np.median(q)), lowest=min(q), highest=max(q))


def rates_cuda(images):
    import torch

    out = {}
    for batch in (1, 4, 16):
        torch.cuda.reset_peak_memory_stats()
        out[batch] = rate(images, batch, device="cuda")
        out[batch]["gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        torch.cuda.empty_cache()
    return out


def per_picture(images, calls, **settings):
    """Milliseconds for one picture per call: the median of several calls, for each picture."""
    extract_batch(images[:1], **settings)
    ms, points = [], []
    for im in images:
        times = []
        for _ in range(calls):
            start = time.perf_counter()
            found = extract_batch([im], **settings)[0]
            times.append(1000 * (time.perf_counter() - start))
        ms.append(round(float(np.median(times)), 1))
        points.append(len(found.xy))
    return dict(median=float(np.median(ms)), lowest=min(ms), highest=max(ms), each=ms, points=points)


def rates_cpu(small, large, threads):
    """The panoramas themselves with one size and 800 points at 1024 x 512, and with five sizes and 3,000 points at 1600 x 800."""
    cases = dict(one_size=(small, dict(budget=800)), five_sizes=(large, dict(budget=3000, sizes="five")))
    out = {}
    for case, (images, settings) in cases.items():
        out[case] = dict(python=dict(ms_one_per_call=per_picture(images, 3, device="python", **settings)))
        for n in threads:
            os.environ["SPHERICAL_SIFT_THREADS"] = str(n)
            sixteen = (images * 16)[:16]
            out[case][f"{n} threads"] = dict(
                ms_one_per_call=per_picture(images, 7, **settings),
                per_second_16_per_call=rate(sixteen, 16, 3 if n == 1 else 7, **settings),
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8], help="thread counts to time on the CPU")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cv.setNumThreads(1)
    originals, large = [], []
    for path in args.images:
        im = cv.imread(path, 0)
        if im is None or im.shape[1] != 2 * im.shape[0]:
            raise ValueError(f"Expected a 2:1 image at {path}")
        originals.append(cv.resize(im, (W, H), interpolation=cv.INTER_AREA))
        large.append(cv.resize(im, (1600, 800), interpolation=cv.INTER_AREA))
    views = [
        v
        for im in originals
        for v in [im, *(warp(im, rotation(a)) for a in ANGLES), *(room(im, z) for z in range(1, 10))]
    ]
    result = dict(device=args.device, image=[W, H], opencv=cv.__version__, numpy=np.__version__)
    start = time.perf_counter()
    extract(originals[0], device=args.device)
    result["first_call_seconds"] = time.perf_counter() - start
    if args.device == "cuda":
        import torch

        result.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__)
        result["panoramas_per_second"] = rates_cuda((views * 2)[:96])
    else:
        before = os.environ.get("SPHERICAL_SIFT_THREADS", "8")
        result["speed"] = rates_cpu(originals, large, args.threads)
        os.environ["SPHERICAL_SIFT_THREADS"] = before
    result["parity"] = compare(views, args.device)
    result["roll"] = roll(originals, args.device)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    result["roll"] = {k: v["total"] for k, v in result["roll"].items()}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
