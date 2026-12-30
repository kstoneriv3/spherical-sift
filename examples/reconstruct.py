"""Compare CPU front ends on one directory of 2:1 PNG or JPEG panoramas."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pycolmap as pc

from spherical_sift import extract, rays


def flipped(image, budget):
    """Pool OpenCV SIFT from the input and a 90 degree x rotation."""
    h, w = image.shape
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

    def pixels(v):
        x, y, z = v.T
        return (
            np.stack([np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))], 1) * w / (2 * np.pi)
            + [w / 2 - 0.5, h / 2 - 0.5]
        ).astype("f")

    grid = rays(np.indices((h, w))[::-1].reshape(2, -1).T, w)
    view = cv.remap(
        image,
        pixels(grid @ R).reshape(h, w, 2),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_WRAP,
    )
    rows = []
    for img, rot in [(image, np.eye(3)), (view, R)]:
        kp, d = cv.SIFT_create(contrastThreshold=0.02).detectAndCompute(img, None)
        if not kp:
            continue
        v = rays(np.array([k.pt for k in kp]), w)
        keep = abs(v[:, 1]) <= abs(v[:, 2])
        rows.append(np.column_stack([[k.response for k in kp], pixels(v @ rot), d])[keep])
    if not rows:
        return np.empty((0, 2), "f"), np.empty((0, 128), "f")
    a = np.vstack(rows)
    a = a[np.argsort(-a[:, 0], kind="stable")[:budget]]
    return a[:, 1:3].astype("f"), np.sqrt(a[:, 3:] / np.maximum(a[:, 3:].sum(1, keepdims=True), 1e-12))


def run(images, out, method, budget=8192):
    cv.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "database.db"
    opts = pc.ImageReaderOptions(camera_model="EQUIRECTANGULAR")
    if method == "default":
        pc.extract_features(
            path,
            images,
            camera_mode=pc.CameraMode.SINGLE,
            reader_options=opts,
            extraction_options=pc.FeatureExtractionOptions(num_threads=3, use_gpu=False),
            device=pc.Device.cpu,
        )
    else:
        with pc.Database.open(path):
            pass
        pc.import_images(path, images, camera_mode=pc.CameraMode.SINGLE, options=opts)
        with pc.Database.open(path) as db:
            for im in sorted(db.read_all_images(), key=lambda x: x.name):
                gray = cv.imread(str(images / im.name), 0)
                xy, d = (extract if method == "spherical" else flipped)(gray, budget)
                db.write_keypoints(im.image_id, xy + 0.5)
                db.write_descriptors(
                    im.image_id,
                    pc.FeatureDescriptors(
                        pc.FeatureExtractorType.SIFT,
                        np.clip(np.rint(512 * d), 0, 255).astype("B"),
                    ),
                )
    pc.match_exhaustive(
        path,
        matching_options=pc.FeatureMatchingOptions(num_threads=3, use_gpu=False),
        device=pc.Device.cpu,
    )
    with pc.Database.open(path) as db:
        stats = {
            "method": method,
            "frames": db.num_images(),
            "features": db.num_keypoints(),
            "verified": db.num_inlier_matches(),
            "registered": 0,
        }
    (out / "models").mkdir()
    models = pc.incremental_mapping(
        path,
        images,
        out / "models",
        options=pc.IncrementalPipelineOptions(num_threads=3),
    )
    if models:
        m = max(models.values(), key=lambda a: a.num_reg_images())
        stats.update(
            registered=m.num_reg_images(),
            points=m.num_points3D(),
            track=m.compute_mean_track_length(),
            error=m.compute_mean_reprojection_error(),
        )
    (out / "result.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", type=Path)
    ap.add_argument("out", type=Path, help="New directory outside the image directory")
    ap.add_argument("--method", choices=["default", "flip", "spherical"], default="spherical")
    args = ap.parse_args()
    run(args.images, args.out, args.method)
