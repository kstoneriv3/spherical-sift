# How to repeat the numbers

## With this repository

| Result | How |
|---|---|
| Rolls of 30°, 60° and 90° on eight panoramas: 18,113 of 19,200 correct, 699 of 728 near the poles | `examples/roll.py` with the panoramas of [panoramas.txt](panoramas.txt). The Python reference and the C++ version give the same counts, the CUDA version 18,119 and 699 |
| One 60° roll of Modern Buildings 2 near the poles: 34 of 34, ordinary SIFT (OpenCV) 0 of 42 | `evaluate` in `examples/roll.py` with `rotation(60)` |
| CPU against GPU, 83,200 descriptors: 36 of 49 with a weak direction and 13 of 79,609 with a clear one differ by more than 0.05 | `benchmarks/compare.py --device cuda`, see [cuda.json](cuda.json) |
| Street reconstruction with COLMAP's default mapper: 60, 70 and 53 of 109 frames | `examples/reconstruct.py`, see [evaluation.md](evaluation.md). Run once with the Python reference and not repeated for this release |

The numbers of the paper *Revisiting spherical SIFT* come from [experiments](../experiments/README.md).

## From research code that is not included

| Result | What is missing |
|---|---|
| The method of Cruz-Mota et al. in the matching picture (2 of 15) | Our port of their program SIFTS 1.1 |
| Six rotated copies of the panorama (423 of 691 near the poles) | The code of that comparison |
| The rows with equal counts, masks and relaxed initialization in [results.csv](results.csv) | The run scripts |
