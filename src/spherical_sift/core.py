"""Spherical localization and oriented RootSIFT: the reference in Python.

native.py computes the same with compiled C++ and threads, and cuda.py on a GPU."""

from typing import NamedTuple

import cv2
import numpy as np

STEP = 2 ** (1 / 3)
DESCRIPTOR_BLUR = 0.72
# Named choices of sizes, with the blur for the gradients relative to the size.
# "five" is the setting of our structure-from-motion pipeline for 1600 x 800 video frames.
EXTRA = "pip install 'spherical-sift[reference] @ git+https://github.com/kstoneriv3/spherical-sift'"
PRESETS = {"five": (tuple(1.6 * STEP**k for k in range(1, 6)), 2**-0.5)}


class Features(NamedTuple):
    """One row per point, strongest first."""

    xy: np.ndarray  # (n, 2) float32, OpenCV pixel centers
    directions: np.ndarray  # (n, 3) unit rays: right, down, forward
    sizes: np.ndarray  # (n,) detection scale in equatorial pixels
    orientations: np.ndarray  # (n,) radians, from east toward down
    strengths: np.ndarray  # (n,) absolute filter response
    descriptors: np.ndarray  # (n, 128) float32 RootSIFT, unit length


def rays(xy, width):
    """ERP pixel centers (OpenCV convention) to right/down/forward unit vectors."""
    lon, lat = ((xy + 0.5) * (2 * np.pi / width) - [np.pi, np.pi / 2]).T
    return np.column_stack((np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)))


class Heat:
    """Cell-centered ERP spherical heat semigroup. Sigma in equatorial pixels."""

    def __init__(self, image):
        try:
            from ducc0 import sht  # ty: ignore[unresolved-import]
        except ImportError as e:
            raise RuntimeError(f"device='python' needs the package ducc0 (GPL): {EXTRA}") from e

        h, w = image.shape
        if w != 2 * h:
            raise ValueError("Expected 2:1 ERP")
        self.shape = h, w
        self.sht = sht
        self.a = sht.analysis_2d(map=image[None].astype(float), geometry="F1", spin=0, lmax=h - 1, nthreads=3)
        ell = np.concatenate([np.arange(m, h) for m in range(h)])
        self.power = -0.5 * ell * (ell + 1) * (np.pi / h) ** 2

    def blur(self, sigma):
        h, w = self.shape
        return self.sht.synthesis_2d(
            alm=self.a * np.exp(self.power * sigma**2),
            geometry="F1",
            spin=0,
            lmax=h - 1,
            ntheta=h,
            nphi=w,
            nthreads=3,
        )[0].astype("f")


def pad(a, n=1):
    """Crossing either pole reverses latitude and adds half a turn."""
    h, w = a.shape[:2]
    out = np.pad(a, [(n, n), (0, 0)] + [(0, 0)] * (a.ndim - 2), mode="symmetric")
    for rows in (slice(n), slice(h + n, None)):
        out[rows] = np.roll(out[rows], w // 2, axis=1)
    return np.pad(out, [(0, 0), (n, n)] + [(0, 0)] * (a.ndim - 2), mode="wrap")


def frame(p):
    e = np.stack((p[..., 2], np.zeros_like(p[..., 0]), -p[..., 0]), -1)
    e /= np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-15)
    return e, np.cross(p, e)


def lookup(p, w):
    x, y, z = np.moveaxis(p, -1, 0)
    return (
        np.stack((np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))), -1) * (w / (2 * np.pi)) + [w / 2 + 1.5, w / 4 + 1.5]
    ).astype("f")


def sample(field, p):
    xy = lookup(p, field.shape[1] - 4)
    return cv2.remap(field, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)


def field_at(image):
    h, w = image.shape
    a = pad(image)
    gy = (a[2:, 1:-1] - a[:-2, 1:-1]) * 0.5
    lat = (np.arange(h) + 0.5 - h / 2) * np.pi / h
    gx = (a[1:-1, 2:] - a[1:-1, :-2]) * 0.5 / np.cos(lat[:, None])
    p = rays(np.indices((h, w))[::-1].reshape(2, -1).T, w).reshape(h, w, 3).astype("f")
    e, n = frame(p)
    return pad((gx[..., None] * e + gy[..., None] * n).astype("f"), 2)


def dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def gradients(field, p, e, n, xy):
    u = xy[..., 0:1] * e + xy[..., 1:2] * n
    r = np.sqrt(dot(u, u))
    sinc = np.sinc(r / np.pi)
    q = p * np.cos(r) + u * sinc
    g = sample(field, q)
    g = g - dot(g, q) * q
    g = g - dot(g, p) / (1 + dot(p, q)) * (p + q)
    return np.hypot(dot(g, e), dot(g, n))[..., 0], np.arctan2(dot(g, n), dot(g, e))[..., 0]


def grid(side, spacing):
    y, x = np.indices((side, side), dtype="f").reshape(2, -1)
    return (np.stack([x, y], -1) - (side - 1) / 2) * spacing


def histogram(xy, mag, a, center):
    index = xy / 3 + center
    coords = np.broadcast_to(index, (*a.shape, 2))
    v = np.concatenate((coords, (a * (4 / np.pi))[..., None]), 2)
    base = np.floor(v).astype(int)
    weight = v - base
    out = np.zeros((len(a), 128))
    for step in np.ndindex(2, 2, 2):
        x, y, k = np.moveaxis(base + step, -1, 0)
        valid = (x >= 0) & (x < 4) & (y >= 0) & (y < 4)
        ids = np.arange(len(a))[:, None] * 128 + 32 * y + 8 * x + k % 8
        values = mag * np.prod(np.where(step, weight, 1 - weight), 2)
        out += np.bincount(ids[valid], values[valid], minlength=out.size).reshape(-1, 128)
    out = np.minimum(out, 0.2 * np.linalg.norm(out, axis=1, keepdims=True))
    return np.sqrt(out / np.maximum(out.sum(1, keepdims=True), 1e-12)).astype("f")


def localize(response, sigma):
    """Refine on isotropic stencils to avoid longitude-dependent rejection."""
    from scipy.ndimage import map_coordinates, spline_filter
    from scipy.spatial import KDTree

    h, w = response.shape
    a = pad(response, 5)
    kernel = np.ones((3, 3), "B")
    high = cv2.dilate(a, kernel)[5:-5, 5:-5]
    low = cv2.erode(a, kernel)[5:-5, 5:-5]
    y, x = np.where(((response == high) & (response > 1)) | ((response == low) & (response < -1)))
    orig = p = rays(np.column_stack((x, y)), w)
    coeff = spline_filter(a)
    unit = np.pi / h
    for _ in range(3):
        e, n = frame(p)
        step = 0.7

        def at(u, v, p=p, e=e, n=n, step=step):
            t = np.hypot(u, v) * unit * step
            q = p * np.cos(t) + (u * e + v * n) * unit * step * np.sinc(t / np.pi)
            return map_coordinates(coeff, (lookup(q, w) + 3).T[::-1], prefilter=False)

        center = at(0, 0)
        xp, xm, yp, ym = at(1, 0), at(-1, 0), at(0, 1), at(0, -1)
        gx, gy = (xp - xm) / 2, (yp - ym) / 2
        xx, yy = xp + xm - 2 * center, yp + ym - 2 * center
        cross = (at(1, 1) + at(-1, -1) - at(1, -1) - at(-1, 1)) / 4
        det = xx * yy - cross**2
        inv = np.divide(step, det, out=np.zeros_like(det), where=det != 0)
        dx, dy = (cross * gy - yy * gx) * inv, (cross * gx - xx * gy) * inv
        t = np.hypot(dx, dy) * unit
        p = p * np.cos(t[:, None]) + (dx[:, None] * e + dy[:, None] * n) * unit * np.sinc(t[:, None] / np.pi)
    keep = (
        (det > (xx + yy) ** 2 / 12.1)
        & (xx * center < 0)
        & (t < 0.25 * unit)
        & (np.linalg.norm(p - orig, axis=1) < 3 * unit)
    )
    order = np.flatnonzero(keep)
    order = order[np.argsort(-abs(center[order]))]
    pairs = KDTree(p[order]).query_pairs(unit * 0.5, output_type="ndarray")
    order = np.delete(order, np.unique(pairs[:, 1]))
    xy = lookup(p[order], w) - 2
    return np.column_stack((xy, np.full(len(order), sigma), abs(center[order])))


def describe(field, points):
    """RootSIFT rows and angles. The first circular moment orients one angular patch per point."""
    w = field.shape[1] - 4
    p = rays(points[:, :2], w)[:, None, :].astype("f")
    e, n = frame(p)
    scale = points[:, 2, None, None].astype("f") * (2 * np.pi / w)
    offsets = grid(19, 0.5)
    mag, a = gradients(field, p, e, n, scale * offsets)
    weights = np.exp(-0.5 * (offsets**2).sum(1) / 1.5**2)
    theta = np.angle((mag * weights * np.exp(1j * a)).sum(1))
    c = np.cos(theta).astype("f")[:, None, None]
    s = np.sin(theta).astype("f")[:, None, None]
    offsets = grid(20, 0.75)
    mag, a = gradients(field, p, c * e + s * n, c * n - s * e, offsets * scale)
    weights = np.exp(-0.5 * (offsets**2).sum(1) / 6**2)
    return histogram(offsets, mag * weights, a, 1.5), theta


def one_size_per_spot(points, unit):
    """Merge sizes. points: x, y, size, strength, strongest first.

    A point goes if a stronger kept one of another size lies within half the smaller size, at least one pixel."""
    from scipy.spatial import KDTree

    if not len(points):
        return points
    v = rays(points[:, :2], round(2 * np.pi / unit))
    reach = max(1, 0.5 * points[:, 2].max()) * unit
    pairs = np.sort(KDTree(v).query_pairs(reach, output_type="ndarray"), 1)
    a, b = pairs.T
    limit = np.maximum(1, 0.5 * np.minimum(points[a, 2], points[b, 2])) * unit
    near = np.linalg.norm(v[a] - v[b], axis=1) < limit
    pairs = pairs[near & (points[a, 2] != points[b, 2])]
    keep = np.ones(len(points), bool)
    for a, b in pairs[np.argsort(pairs[:, 0], kind="stable")].tolist():
        if keep[a]:
            keep[b] = False
    return points[keep]


def select(per_size, mask, budget, unit):
    """Apply the mask and the budget to the points of each size, then merge the sizes."""
    kept = []
    for points in per_size:
        if mask is not None:
            x, y = np.floor(points[:, :2] + 0.5).astype(int).T
            h, w = mask.shape
            points = points[mask[y.clip(0, h - 1), x % w] != 0]
        kept.append(points[:budget])
    if len(kept) == 1:
        return kept[0]
    points = np.concatenate(kept)
    points = points[np.argsort(-points[:, 3], kind="stable")]
    return one_size_per_spot(points, unit)[:budget]


def pack(points, descriptors, angles, width):
    xy = points[:, :2].astype("f")
    return Features(xy, rays(xy, width), points[:, 2], angles, points[:, 3], descriptors)


def features_cpu(image, budget, sizes, blur, batch, mask):
    heat = Heat(image)
    per_size = []
    for size in sizes:
        difference = heat.blur(size * STEP**0.5) - heat.blur(size * STEP**-0.5)
        per_size.append(localize(difference / np.log(STEP), size))
    points = select(per_size, mask, budget, np.pi / image.shape[0])
    d, theta = np.empty((len(points), 128), "f"), np.empty(len(points))
    for size in sizes:
        rows = np.flatnonzero(points[:, 2] == size)
        if len(rows):
            field = field_at(heat.blur(blur * size))
        for i in range(0, len(rows), batch):
            part = rows[i : i + batch]
            d[part], theta[part] = describe(field, points[part])
    return pack(points, d, theta, image.shape[1])


def resolve(base, sizes):
    """Sizes and relative descriptor blur."""
    if isinstance(sizes, str):
        if sizes not in PRESETS:
            raise ValueError(f"Unknown sizes {sizes!r}. Known: {', '.join(PRESETS)}")
        return PRESETS[sizes]
    sizes = (base,) if sizes is None else tuple(float(q) for q in sizes)
    if not sizes or len(set(sizes)) < len(sizes) or not all(np.isfinite(q) and q > 0 for q in sizes):
        raise ValueError("Expected distinct positive sizes")
    return sizes, DESCRIPTOR_BLUR


def check(image, budget, base, batch, mask):
    if image.ndim != 2 or image.dtype != np.uint8 or image.shape[0] < 16 or image.shape[1] != 2 * image.shape[0]:
        raise ValueError("Expected a 2:1 uint8 grayscale image at least 16 pixels high")
    if (
        not isinstance(budget, (int, np.integer))
        or budget < 0
        or not isinstance(batch, (int, np.integer))
        or not 1 <= batch < 32767
        or not np.isfinite(base)
        or base <= 0
    ):
        raise ValueError("Expected nonnegative budget, positive scale and batch in 1..32766")
    if mask is not None and mask.shape != image.shape:
        raise ValueError("Mask and image dimensions differ")


def extract_batch(images, budget=800, base=2.0, batch=256, masks=None, *, device="cpu", sizes=None):
    """Features of several equally sized images, one Features tuple per image.

    See extract for the arguments. masks: one entry per image, each an array or None.
    device="cpu" compiles C++ code on first use and runs it with threads. It needs a C++ compiler.
    device="python" runs the slower Python reference. It needs the extra "reference".
    device="cuda" filters and describes all images together. It needs PyTorch with
    CUDA and, once, the CUDA compiler nvcc.
    """
    images = list(images)
    masks = [None] * len(images) if masks is None else list(masks)
    if len(masks) != len(images) or len({im.shape for im in images}) > 1:
        raise ValueError("Expected images of one size and one mask per image")
    for image, mask in zip(images, masks):
        check(image, budget, base, batch, mask)
    if device != "python" and images and images[0].shape[0] % 2:
        raise ValueError("Expected an even image height. Only device='python' takes an odd one")
    if device not in ("cpu", "cuda", "python"):
        raise ValueError(f"Unknown device {device!r}. Expected cpu, cuda or python")
    sizes, blur = resolve(base, sizes)
    out = [None] * len(images)
    busy = [i for i, im in enumerate(images) if budget and im.max() != im.min()]
    if device == "cuda" and busy:
        try:
            from .cuda import extractor
        except ImportError as e:
            raise RuntimeError(f"device='cuda' needs PyTorch with CUDA, see the README ({e})") from e

        found = extractor(images[0].shape[0])(
            np.stack([images[i] for i in busy]), budget, sizes, blur, [masks[i] for i in busy]
        )
    elif device == "cpu" and busy:
        from .native import features_batch

        found = features_batch([images[i] for i in busy], budget, sizes, blur, [masks[i] for i in busy])
    else:
        found = [features_cpu(images[i], budget, sizes, blur, batch, masks[i]) for i in busy]
    for i, f in zip(busy, found):
        out[i] = f
    nothing = np.empty((0, 4)), np.empty((0, 128), "f"), np.empty(0)
    return [pack(*nothing, images[0].shape[1]) if f is None else f for f in out]


def extract(image, budget=800, base=2.0, batch=256, mask=None, *, device="cpu", sizes=None):
    """Extract float32 OpenCV pixel centers (N,2) and RootSIFT rows (N,128).

    Input is a uint8 grayscale equirectangular image, width twice its height.
    Base specifies equatorial pixels. A nonzero mask selects allowed centers.
    device: "cpu", "cuda" or "python", see extract_batch. sizes: search several sizes in place of base, either
    a sequence in equatorial pixels or "five", the setting of our video pipeline.
    extract_batch also returns rays, sizes and orientations.
    """
    f = extract_batch([image], budget, base, batch, [mask], device=device, sizes=sizes)[0]
    return f.xy, f.descriptors
