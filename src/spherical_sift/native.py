"""The extractor of core.py in C++ with threads. native.cpp is compiled once, on first use, by the C++ compiler here."""

import ctypes as ct
import hashlib
import os
import platform
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .core import EXTRA, pack

FLAGS = "-O3 -std=c++17 -pthread -shared -fPIC -fno-math-errno -fno-trapping-math -Wno-psabi".split()


class NoCompiler(RuntimeError):
    """native.cpp could not be compiled on this machine."""

    def __init__(self, problem):
        super().__init__(
            f"{problem}\nThere are two ways out:\n"
            "1. Install a C++ compiler (Ubuntu: sudo apt install g++, macOS: xcode-select --install), "
            "or name one in CXX.\n"
            f"2. Use the slower Python version: {EXTRA}, then pass device='python'."
        )


def compiler():
    """The command in $CXX, or g++, clang++ or c++."""
    if os.environ.get("CXX"):
        return shlex.split(os.environ["CXX"])
    for name in ("g++", "clang++", "c++"):
        if shutil.which(name):
            return [name]
    raise NoCompiler("device='cpu' compiles C++ code once, and no C++ compiler was found.")


def processor():
    """What -march=native depends on: a home folder can be shared between machines."""
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return "".join(sorted({q for q in lines if q.startswith(("model name", "flags", "Features", "CPU part"))}))
    except OSError:
        return platform.processor() + platform.machine()


@lru_cache(maxsize=1)
def library():
    """The compiled code, kept in ~/.cache/spherical-sift (or $SPHERICAL_SIFT_CACHE)."""
    source = Path(__file__).with_name("native.cpp")
    command = compiler()
    try:
        version = subprocess.run([*command, "--version"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise NoCompiler(f"The C++ compiler {shlex.join(command)} does not run: {e}") from e
    key = "\n".join([*command, *FLAGS, version, processor()]).encode()
    key = hashlib.sha256(source.read_bytes() + key).hexdigest()[:16]
    cache = Path(os.environ.get("SPHERICAL_SIFT_CACHE", Path.home() / ".cache/spherical-sift"))
    out = cache / f"native-{key}.so"
    if not out.exists():
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise NoCompiler(f"Cannot write to {cache}. Set SPHERICAL_SIFT_CACHE to another folder") from e
        part = out.with_suffix(f".{os.getpid()}.so")
        for fast in (["-march=native"], []):  # some compilers do not know this processor
            r = subprocess.run([*command, *FLAGS, *fast, str(source), "-o", str(part)], capture_output=True, text=True)
            if not r.returncode:
                break
        else:
            raise NoCompiler(f"{shlex.join(command)} could not compile native.cpp:\n{r.stderr[-2000:]}")
        os.replace(part, out)
    try:
        lib = ct.CDLL(str(out))
    except OSError as e:
        raise NoCompiler(f"The compiled code does not load: {e}") from e
    lib.spherical_sift_extract.argtypes = [
        *(ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int, ct.c_double, ct.c_void_p, ct.c_int),
        *[ct.c_void_p] * 5,
    ]
    return lib


def default_threads():
    """$SPHERICAL_SIFT_THREADS, or the processors this program may use, at most 16."""
    if os.environ.get("SPHERICAL_SIFT_THREADS"):
        return max(1, int(os.environ["SPHERICAL_SIFT_THREADS"]))
    return min(16, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)


def features(image, budget, sizes, blur, mask, threads):
    h, w = image.shape
    room = min(budget, h * w * len(sizes))
    image = np.ascontiguousarray(image)
    mask = None if mask is None else np.ascontiguousarray(mask != 0, np.uint8)
    sizes = np.array(sizes, float)
    xy, d = np.empty((room, 2), "f"), np.empty((room, 128), "f")
    size, angle, strength = np.empty((3, room))
    n = library().spherical_sift_extract(
        *(image.ctypes.data, h, room, sizes.ctypes.data, len(sizes), blur),
        *(None if mask is None else mask.ctypes.data, threads),
        *(q.ctypes.data for q in (xy, size, angle, strength, d)),
    )
    if n < 0:
        raise MemoryError("Not enough memory") if n == -2 else ValueError("Unsupported image or sizes")
    points = np.column_stack((xy[:n], size[:n], strength[:n]))
    return pack(points, d[:n].copy(), angle[:n].copy(), w)


def features_batch(images, budget, sizes, blur, masks, threads=None):
    """One Features tuple per image. With at least as many images as threads, each thread takes whole images."""
    threads = threads or default_threads()
    library()
    if threads > 1 and len(images) >= threads:
        with ThreadPoolExecutor(threads) as pool:
            return list(pool.map(lambda q: features(q[0], budget, sizes, blur, q[1], 1), zip(images, masks)))
    return [features(im, budget, sizes, blur, mask, threads) for im, mask in zip(images, masks)]
