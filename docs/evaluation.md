# Evaluation notes

The paired roll experiment uses the dependencies in [reference.txt](reference.txt). The default reconstruction experiment uses [sfm.txt](sfm.txt). These are separate environments. Small changes to interpolation and weak orientation moments can change descriptor values between versions.

The street sample covers Paris, Lyon and Marseille. Two Paris passes come from the same collection. Each row of [streets.csv](streets.csv) gives one SD image URL and its SHA-256 digest, recorded 19 December 2026. For the default runs decode the JPEG with OpenCV in grayscale, resize to 1024 × 512 with INTER_AREA and save as a lossless PNG using the frame column for its filename. Keep each segment in a separate directory. Use the three commands in the README once per segment.

In [results.csv](results.csv), default_budget compares stock CPU COLMAP SIFT, two-view rectification and the fixed spherical extractor. The flip option rotates 90° about the horizontal axis, keeps the less distorted region of each view and pools by response. Matching and mapping use three CPU threads with default geometric settings. Model selection takes the most registered frames. Failures count as zero. Results can vary with scheduling and random initialization. The error column is mean reprojection error in pixels on the selected points. The verified column counts two-view inlier matches across all pairs, including pairs outside the final map.

The separate matched rows reuse unmasked, equal-count ordinary OpenCV SIFT (pr1), two-view (pr2) and fixed spherical (fixed) databases, with default mapping thresholds. Each front end supplies 800 features per image. Across the street segments they yield 51,073, 51,530 and 60,190 verified matches respectively. All fail to register a model at these thresholds. These rows do not use COLMAP's default extractor. Their run scripts are not part of this repository.

The two cube rows per method are simulated rooms textured with Modern Buildings 2 and Potsdamer Platz. They are illustrative and have different camera motion from the street captures. This repository does not contain the simulation. See [cuda.md](cuda.md) for the GPU version.
