"""Run an experiment on some or all of its scenes. Results go to data/results. See README.md.

python run.py ablation|comparison|layouts [SCENE ...] [--jobs 8]"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("DUCC0_NUM_THREADS", "1")

import cruz_mota
import cv2
import matching
import methods
import numpy as np
import planes
import scenes

from spherical_sift import core
from spherical_sift.multiscale import orientation_from_sum

SUM, HISTOGRAM = orientation_from_sum, methods.orientation_from_histogram


def ablation(image):
    """Table 1 and Appendix D."""
    return cruz_mota.ablation(image)


def comparison(image):
    """Figure 4, Table 2 and Appendix G. Every method detects its own keypoints."""
    layouts = {
        "Ordinary SIFT": planes.Copies(1),
        "12 views (COLMAP)": planes.colmap_views(),
        "Six rotated panoramas": planes.Copies(6, wrap=64),
    }
    out = {name: methods.in_plane(image, layout) for name, layout in layouts.items()}
    out["Ours"] = methods.on_sphere(image)[0]
    out["Cruz-Mota et al."] = cruz_mota.detect(image)
    earlier = {"search": methods.earlier_search, "doubles": False}
    for name, layout in layouts.items():
        out[f"{name}, earlier search"] = methods.in_plane(image, layout, **earlier)
    out["Ours, earlier search"] = methods.on_sphere(image, **earlier)[0]
    return out


def layouts(image):
    """Appendices E and F, with the earlier search: how many copies or views, and which scales."""
    pictures = {f"copies {n}": planes.Copies(n) for n in (1, 2, 3, 4, 6, 12)}
    pictures |= {f"copies {n} offset": planes.Copies(n, offset=True) for n in (2, 3, 4, 6, 12)}
    pictures |= {f"views {n}": planes.polyhedron_views(n) for n in (6, 12, 42, 162)}
    pictures["COLMAP"] = planes.colmap_views()
    out = {}
    for scales, search in (("all scales", methods.earlier_search), ("one scale", methods.one_size_search)):
        for name, layout in pictures.items():
            out[f"{name}, {scales}"] = methods.in_plane(image, layout, search, orient=HISTOGRAM)
        both = methods.on_sphere(image, search, doubles=False, orientations=(HISTOGRAM, SUM))
        out[f"sphere histogram, {scales}"], out[f"sphere sum, {scales}"] = both
    for name, sizes in (("one size", None), ("five sizes", "five")):
        f = core.extract_batch([image], methods.BUDGET, device="python", sizes=sizes)[0]
        out[f"single-scale version, {name}"] = methods.Description(f.directions, np.arange(len(f.xy)), f.descriptors)
    return out


def score_ablation(a, b, first, second):
    """Rows as in matching.score, with the matching rule of the ablation."""
    p, q = matching.match_descriptors(a, b)
    v = a.rays.astype(float)
    true = scenes.true_rays(first, second, v)
    correct = np.zeros(len(v), bool)
    correct[p[np.linalg.norm(true[p] - b.rays[q], axis=1) < matching.LIMIT]] = True
    return np.column_stack((matching.latitude(v), matching.latitude(true), correct, correct)).astype("f")


def run(experiment, scene):
    file = scenes.DATA / "results" / experiment / f"{scene}.npz"
    if file.exists():
        return
    cv2.setNumThreads(1)
    poses, pairs = {
        "ablation": scenes.rolls,
        "comparison": lambda: scenes.random_rotations(scene),
        "layouts": scenes.rolls_and_translations,
    }[experiment]()
    extract = {"ablation": ablation, "comparison": comparison, "layouts": layouts}[experiment]
    score = score_ablation if experiment == "ablation" else matching.score
    panorama, heading = scenes.original(scene), scenes.heading_of_scene(scene)
    first, rows = {}, {}
    for name in dict.fromkeys([p.first for p in pairs] + [p.second for p in pairs]):
        found = extract(scenes.render(panorama, poses[name], heading))
        for pair in pairs:
            if name == pair.first:
                first[name] = found
            if name != pair.second:
                continue
            for method, b in found.items():
                a = first[pair.first][method.replace(" offset", "")]  # only the second picture has offset copies
                r = score(a, b, poses[pair.first], poses[pair.second])
                rows.setdefault(f"{pair.kind}|{method}", []).append(r)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, **{k: np.concatenate(v) for k, v in rows.items()})
    print(experiment, scene, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["ablation", "comparison", "layouts"])
    parser.add_argument("scenes", type=int, nargs="*")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    everything = {
        "ablation": scenes.ABLATION_SCENES,
        "comparison": scenes.COMPARISON_SCENES,
        "layouts": scenes.LAYOUT_SCENES,
    }[args.experiment]
    with ProcessPoolExecutor(args.jobs) as pool:
        for job in [pool.submit(run, args.experiment, i) for i in args.scenes or everything]:
            job.result()
