# CUDA notes

`src/spherical_sift/cuda.py` and `cuda.cu` are the GPU version of the package.

## How it differs from the Python reference

It follows the Python reference step by step. Two things differ:

* The spherical harmonic transform is a set of matrix products in double precision. The reference calls DUCC. Both give the same blurred image to within 0.00001 of 255 gray levels in our test.
* Descriptors use exact bilinear weights. OpenCV in the reference rounds each sample position to 1/32 pixel. Where the gradients around a point nearly cancel, that small change can turn the patch and change its descriptor.

`nvcc` compiles the kernels once into `~/.cache/spherical-sift`, or the folder in `SPHERICAL_SIFT_CACHE`. `CUDA_HOME` chooses the toolkit and `NVCC_CCBIN` the C++ compiler. If the toolkit is older than the GPU, portable code is built and the driver finishes it. Tested with CUDA 12.8, and with CUDA 12.0 and g++ 12, both on an RTX 5090.

The height must be even. Matrix memory and work grow with the cube of the height.

## Measurements

~~~bash
python benchmarks/compare.py PANORAMA.jpg ... --device cuda --out result.json
~~~

With the eight panoramas of [panoramas.txt](panoramas.txt) this gives [cuda.json](cuda.json). Each panorama is resized to 1024 × 512 and yields 13 pictures: the original, three rolls and nine views along a walk through a cube that carries it.

| | Reference | GPU |
|---|---:|---:|
| Correct matches, all rolls | 18,113 / 19,200 | 18,119 / 19,200 |
| Correct matches near the poles | 699 / 728 | 699 / 728 |

Row by row, 83,200 points on 104 pictures:

* Same number, same order, same positions.
* Distance between the two descriptors of a point (each has length 1): median 0.0026, 99% below 0.033, largest 0.587.
* The large ones have almost no preferred direction. Divide the length of the gradient sum by the sum of the lengths. Below 0.01, 36 of 49 points differ by more than 0.05. At 0.1 or more, 13 of 79,609 do.

Speed: 96 pictures per pass, one warm-up pass, then seven timed passes. Upload, filtering, ranking, description and download count. Decoding, table setup and matching do not.
