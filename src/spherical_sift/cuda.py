"""The extractor of core.py on an NVIDIA GPU: same formulas, same order of operations.

The spherical harmonic transform is written as matrix products in double precision, one matrix per group of
orders. Extrema, refinement and descriptors are the kernels in cuda.cu. Ranking and the removal of close
duplicates run on the host. Descriptors use exact bilinear weights, where OpenCV on the CPU rounds a sample
position to 1/32 pixel.
"""

import ctypes as ct
import hashlib
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .core import STEP, lookup, pack, select

GROUP = 32  # orders handled by one matrix product


def compiler():
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and (Path(root) / "bin/nvcc").is_file():
            return str(Path(root) / "bin/nvcc")
    path = shutil.which("nvcc")
    if not path:
        raise RuntimeError("device='cuda' needs nvcc once. Install the CUDA toolkit or set CUDA_HOME")
    return path


def target(nvcc):
    """Compile for this GPU. An older compiler makes portable code that the driver finishes for a newer GPU."""
    major, minor = torch.cuda.get_device_capability()
    text = subprocess.run([nvcc, "--help"], capture_output=True, text=True, check=True).stdout
    known = {int(q) for q in re.findall(r"['\"]?sm_(\d+)\b", text)}
    here = 10 * major + minor
    if here in known:
        return [f"-arch=sm_{here}"]
    older = [q for q in known if q < here]
    if not older:
        raise RuntimeError(f"{nvcc} does not support this GPU (sm_{here})")
    return ["-gencode", f"arch=compute_{max(older)},code=compute_{max(older)}"]


@lru_cache(maxsize=1)
def library():
    """The kernels, compiled on first use and kept in ~/.cache/spherical-sift (or $SPHERICAL_SIFT_CACHE)."""
    if not torch.cuda.is_available():
        raise RuntimeError("device='cuda' needs an NVIDIA GPU and a PyTorch build with CUDA")
    nvcc = compiler()
    source = Path(__file__).with_name("cuda.cu")
    flags = ["--shared", "--cudart", "shared", "-Xcompiler", "-fPIC", "-O3", "-std=c++17", "--fmad=false"]
    flags += target(nvcc)
    host = os.environ.get("NVCC_CCBIN") or shutil.which("g++")
    if host:
        flags += ["-ccbin", host]  # nvcc would take gcc, which may lack its C++ part
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    key = hashlib.sha256(source.read_bytes() + " ".join([nvcc, version, *flags]).encode()).hexdigest()[:16]
    cache = Path(os.environ.get("SPHERICAL_SIFT_CACHE", Path.home() / ".cache/spherical-sift"))
    out = cache / f"kernels-{key}.so"
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(f".{os.getpid()}.so")
        r = subprocess.run([nvcc, *flags, str(source), "-o", str(part)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"The CUDA kernels could not be compiled:\n{r.stderr[-2000:]}")
        os.replace(part, out)
    return ct.CDLL(str(out))


def call(lib, name, *args):
    """Run a kernel. Tensors pass their address, numbers pass as int."""
    values = [ct.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ct.c_int(a) for a in args]
    code = getattr(lib, name)(*values, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
    if code:
        raise RuntimeError(f"CUDA kernel {name} failed with error {code}")


def legendre(first, last, h, x):
    """Normalized Legendre functions, (last - first, h, len(x)). Entry [m - first, j] has order m and degree
    m + j, and is zero from degree h on."""
    m, k = np.arange(first, last)[:, None].astype(float), np.arange(1, last)
    log = np.r_[0, np.cumsum(np.log1p(-0.5 / k))][first:last, None] / 2
    log = log + 0.5 * np.log((2 * m + 1) / (4 * np.pi)) + m * 0.5 * np.log1p(-x * x)[None]
    out = np.zeros((last - first, h, len(x)))
    out[:, 0] = np.exp(log)
    for j in range(1, h - first):
        d = m + j
        q = x * out[:, j - 1]
        if j > 1:
            q -= np.sqrt(((d - 1) ** 2 - m * m) / (4 * (d - 1) ** 2 - 1)) * out[:, j - 2]
        out[:, j] = np.where(d < h, np.sqrt((4 * d * d - 1) / (d * d - m * m)) * q, 0)
    return out


def tables(h):
    """For each group of orders, two arrays (orders, 2, degrees, h / 2): from rows to harmonics and back. The 2
    separates harmonics that are even and odd across the equator. A row value is spread by its cosine or sine
    series and integrated with the Gauss-Legendre rule, which is exact here."""
    half, unit, k = h // 2, np.pi / h, np.arange(h)
    rows = (np.arange(half) + 0.5) * unit
    x, w = np.polynomial.legendre.leggauss(h)
    a = np.arccos(x)
    even = np.cos(a[:, None] * k) * np.where(k, 2, 1) / h @ np.cos(k[:, None] * rows)
    odd = np.sin(a[:, None] * (k + 1)) * np.where(k + 1 < h, 2, 1) / h @ np.sin((k + 1)[:, None] * rows)
    for i in range(0, h, GROUP):
        n, degrees = min(GROUP, h - i), (h - i + 1) // 2
        p = legendre(i, i + n, h, x)
        to = np.stack([2 * np.pi * (p[m] * w) @ (odd if (i + m) % 2 else even) for m in range(n)])
        back = legendre(i, i + n, h, np.cos(rows))
        yield [
            np.ascontiguousarray(q[:, : 2 * degrees].reshape(n, degrees, 2, half).swapaxes(1, 2)) for q in (to, back)
        ]


def border(a, n):
    """Images (b, h, w) with n more pixels on every side. Rows beyond a pole continue half a turn away."""
    half = a.shape[2] // 2
    a = torch.cat([a[:, :n].flip(1).roll(half, 2), a, a[:, -n:].flip(1).roll(half, 2)], 1)
    return torch.cat((a[:, :, -n:], a, a[:, :, :n]), 2)


@lru_cache(maxsize=2)
def extractor(height):
    """Tables take a few seconds to build, so the last two heights stay on the GPU."""
    return Extractor(height)


class Extractor:
    """All images have this height, which must be even. library: cuda.cu as a loaded ctypes library, for programs
    that compile it themselves (with --fmad=false)."""

    def __init__(self, height, library=library):
        if height % 2:
            raise ValueError("device='cuda' needs an even image height")
        self.library = library() if callable(library) and not isinstance(library, ct.CDLL) else library
        self.library.suppress.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_double, ct.c_void_p]
        self.h, self.w, self.unit = height, 2 * height, np.pi / height
        self.groups = [[torch.from_numpy(q).cuda() for q in pair] for pair in tables(height)]
        real = dict(device="cuda", dtype=torch.float64)
        degree = torch.arange(height, **real)
        self.power = -0.5 * degree * (degree + 1) * self.unit**2
        lon = (torch.arange(self.w, **real) + 0.5) * self.unit - np.pi
        lat = (torch.arange(height, **real) + 0.5) * self.unit - np.pi / 2
        s, c, self.cos = lon.sin()[None], lon.cos()[None], lat.cos()[:, None]
        down = lat.sin()[:, None].expand(height, self.w)
        self.rays = torch.stack((s * self.cos, down, c * self.cos), -1).contiguous()
        east = torch.stack((c.expand(height, -1), torch.zeros_like(down), -s.expand(height, -1)), -1)
        self.east, self.south = east.float(), torch.linalg.cross(self.rays, east).float()

    def blurs(self, images, sigmas):
        """Heat blur of images (b, h, w) at each sigma, in equatorial pixels: (sigmas, b, h, w), float32."""
        h, half, b, s = self.h, self.h // 2, len(images), len(sigmas)
        f = torch.fft.rfft(images.double(), norm="forward")[:, :, :h]
        north, south = f[:, :half], f.flip(1)[:, :half]
        f = torch.view_as_real(torch.stack((north + south, north - south)).permute(3, 0, 2, 1).contiguous())
        f = f.flatten(3)  # order, even or odd, row, image and part
        fade = torch.stack([torch.exp(self.power * q**2) for q in sigmas], -1)
        out = torch.zeros((s, b, h, h + 1), dtype=torch.complex128, device="cuda")
        for g, (to, back) in enumerate(self.groups):
            i = g * GROUP
            n, degrees = to.shape[0], to.shape[2]
            a = to @ f[i : i + n]
            m, side = torch.arange(n, device="cuda")[:, None, None], torch.arange(2, device="cuda")[:, None]
            degree = i + m + side + 2 * torch.arange(degrees, device="cuda")
            weight = torch.where((degree < h)[..., None], fade[degree.clamp_max(h - 1)], 0)
            a = (weight[..., None] * a[..., None, :]).flatten(3)
            z = torch.view_as_complex((back.mT @ a).unflatten(3, (s, b, 2)).contiguous())
            out[:, :, :half, i : i + n] = (z[:, 0] + z[:, 1]).permute(2, 3, 1, 0)
            out[:, :, half:, i : i + n] = (z[:, 0] - z[:, 1]).flip(1).permute(2, 3, 1, 0)
        return torch.fft.irfft(out, n=self.w, norm="forward").float()

    def localize(self, responses, size):
        """For each response image (b, h, w), its points: x, y, size, strength. The strongest comes first.

        All images go to the GPU before the first result is read, so the host waits only twice."""
        b, h, w = responses.shape
        coefficients = responses.new_empty((b, h + 10, w + 10))
        flags = torch.empty((b, h * w), dtype=torch.uint8, device="cuda")
        for one, a, f in zip(responses, coefficients, flags):
            call(self.library, "find_peaks", h, one, a, f)
        frame, ids = torch.nonzero(flags, as_tuple=True)
        counts = np.bincount(frame.cpu().numpy(), minlength=b)
        ids, n = ids.int(), len(ids)
        where, strength = responses.new_empty((n, 3)), responses.new_empty(n)
        keep = torch.empty(n, dtype=torch.uint8, device="cuda")
        ends = np.cumsum(counts)
        for a, i, j in zip(coefficients, (ends - counts).tolist(), ends.tolist()):
            if i < j:
                part = where[i:j], strength[i:j], keep[i:j]
                call(self.library, "place_peaks", j - i, h, a, self.rays, ids[i:j], *part)
        where, strength, keep = where.cpu().numpy(), abs(strength).cpu().numpy(), keep.cpu().numpy()
        cuts = ends[:-1]
        return [
            self.rank(np.ascontiguousarray(v), r, k, size)
            for v, r, k in zip(np.split(where, cuts), np.split(strength, cuts), np.split(keep, cuts))
        ]

    def rank(self, v, strength, keep, size):
        """Sort by strength and drop points within half a pixel of a stronger one."""
        order = np.flatnonzero(keep)
        order = np.ascontiguousarray(order[np.argsort(-strength[order])], np.int32)
        kept = np.empty(len(order), np.int32)
        n = self.library.suppress(v.ctypes.data, order.ctypes.data, len(order), self.unit / 2, kept.ctypes.data)
        kept = kept[:n]
        return np.column_stack((lookup(v[kept], self.w) - 2, np.full(n, size), strength[kept]))

    def gradients(self, blurred):
        """Cartesian tangent gradients (b, h + 4, w + 4, 3) of images (b, h, w)."""
        a = border(blurred, 1)
        down = (a[:, 2:, 1:-1] - a[:, :-2, 1:-1]) * 0.5
        right = (a[:, 1:-1, 2:] - a[:, 1:-1, :-2]) * 0.5
        field = (right.double() / self.cos)[..., None] * self.east.double() + (down[..., None] * self.south).double()
        return border(field.float(), 2).contiguous()

    @torch.no_grad()
    def __call__(self, images, budget, sizes, blur, masks):
        sigmas = sorted({q * f for q in sizes for f in (STEP**0.5, STEP**-0.5, blur)})
        level = {q: i for i, q in enumerate(sigmas)}
        heat = self.blurs(torch.from_numpy(images).cuda(), sigmas)
        found = [[] for _ in images]
        for size in sizes:
            response = heat[level[size * STEP**0.5]] - heat[level[size * STEP**-0.5]]
            response = (response.double() / np.log(STEP)).contiguous()
            for points, new in zip(found, self.localize(response, size)):
                points.append(new)
        points = [select(p, mask, budget, self.unit) for p, mask in zip(found, masks)]
        frame = np.repeat(np.arange(len(points)), [len(p) for p in points])
        every = np.concatenate(points)
        d, angles = np.empty((len(every), 128), "f"), np.empty(len(every))
        for size in sizes:
            rows = np.flatnonzero(every[:, 2] == size)
            if not len(rows):
                continue
            keys = torch.from_numpy(np.ascontiguousarray(every[rows, :3], "f")).cuda()
            frames = torch.from_numpy(frame[rows].astype(np.int32)).cuda()
            out = torch.empty((len(rows), 128), device="cuda")
            theta = torch.empty(len(rows), device="cuda")
            field = self.gradients(heat[level[size * blur]])
            call(self.library, "describe", len(rows), self.h, field, keys, frames, out, theta)
            d[rows], angles[rows] = out.cpu().numpy(), theta.cpu().numpy()
        cuts = np.cumsum([len(p) for p in points])[:-1]
        return [pack(p, a, b, self.w) for p, a, b in zip(points, np.split(d, cuts), np.split(angles, cuts))]
