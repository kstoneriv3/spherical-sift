"""Extract the features of one panorama: spherical-sift panorama.jpg features.npz"""

import argparse

import cv2
import numpy as np

from .core import PRESETS, extract_batch


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spherical-sift", description=__doc__)
    ap.add_argument("image", help="equirectangular picture, twice as wide as high")
    ap.add_argument(
        "output",
        help="npz file with xy, directions, sizes, orientations, strengths and descriptors",
    )
    ap.add_argument("--device", choices=["cpu", "cuda", "python"], default="cpu")
    ap.add_argument("--budget", type=int, default=800, help="most points to keep")
    ap.add_argument(
        "--sizes",
        nargs="+",
        default=["2"],
        help=f"scales in equatorial pixels, or one of: {', '.join(PRESETS)}",
    )
    ap.add_argument("--width", type=int, default=1024, help="resize to this width; 0 keeps the size")
    ap.add_argument("--mask", help="picture of the same size; black hides points")
    args = ap.parse_args(argv)

    def read(path, interpolation):
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape[1] != 2 * image.shape[0]:
            ap.error(f"{path} is not a readable picture that is twice as wide as high")
        if args.width and image.shape[1] != args.width:
            size = (args.width, args.width // 2)
            image = cv2.resize(image, size, interpolation=interpolation)
        return image

    image = read(args.image, cv2.INTER_AREA)
    mask = read(args.mask, cv2.INTER_NEAREST) if args.mask else None
    named = len(args.sizes) == 1 and args.sizes[0] in PRESETS
    try:
        sizes = args.sizes[0] if named else [float(q) for q in args.sizes]
        features = extract_batch([image], args.budget, masks=[mask], device=args.device, sizes=sizes)[0]
    except (ValueError, RuntimeError) as problem:
        ap.error(str(problem))
    np.savez_compressed(args.output, width=image.shape[1], **features._asdict())
    print(f"{len(features.xy)} points at {image.shape[1]} x {image.shape[0]}")


if __name__ == "__main__":
    main()
