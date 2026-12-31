# Spherical RootSIFT

Extract 128-dimensional local features directly from a 360° equirectangular panorama. Use it when camera roll moves recognizable detail toward the poles. It returns pixel coordinates and floating-point RootSIFT descriptors, ready for Euclidean matching. It runs on any CPU with fast C++ code, or on an NVIDIA GPU with `device="cuda"`.

![The same window near the equator and the pole, with an angular sampling grid and its tangent-plane reconstruction](docs/patch.png)

Near a pole, one pixel covers less east–west distance. A square window in the image can bend around the scene. The extractor smooths on the sphere, finds extrema at one angular scale and transports the sampled gradients into a common tangent plane. A weighted vector sum orients the patch. A 4 × 4 × 8 histogram describes it.

## Polar feature matches under camera roll

A window near the equator can stretch across the top of a panorama when the camera rolls. The lines show which features each extractor still matches near a pole. The counts include every eligible feature, even if the matcher found no partner.

<img src="docs/matching.png" width="480" alt="Three stacked views of the same panorama pair with correct polar matches for ordinary SIFT (0/42), the method of Cruz-Mota et al. (2/15) and our spherical SIFT (34/34).">

[Modern Buildings 2](https://polyhaven.com/a/modern_buildings_2) from Poly Haven (CC0), rolled 60°. Each extractor selects its own features. This example illustrates a visible difference. The dashed lines mark 75° latitude in each hemisphere. Up to 12 correct matches are drawn per panel.

## Install

In a Python environment (3.10 or newer), without a graphics card:

~~~bash
pip install git+https://github.com/kstoneriv3/spherical-sift
~~~

The first call compiles one C++ file, which takes a few seconds, and keeps the result in `~/.cache/spherical-sift`. It needs `g++` or `clang++` (Ubuntu: `sudo apt install g++`, macOS: `xcode-select --install`). We test on Linux.

No compiler? Install the readable Python reference as well, and pass `device="python"`. It finds the same features, more slowly. It uses [DUCC](https://gitlab.mpcdf.mpg.de/mtr/ducc), which is under the GNU GPL:

~~~bash
pip install 'spherical-sift[reference] @ git+https://github.com/kstoneriv3/spherical-sift'
~~~

## Try it on the included panorama

~~~bash
git clone https://github.com/kstoneriv3/spherical-sift
cd spherical-sift
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c docs/reference.txt -e .
python examples/roll.py docs/buildings.png
~~~

The example rolls the same panorama by 30°, 60° and 90°. It knows the destination of every keypoint, including ones the target detector missed. The reference run gives

~~~text
Ordinary   all 768/2400   near poles 0/104
Spherical  all 2270/2400   near poles 79/84
~~~

## Use it in a matcher

~~~python
import cv2
from spherical_sift import extract, rays

image = cv2.imread("docs/buildings.png", cv2.IMREAD_GRAYSCALE)
xy, descriptors = extract(image, budget=800, base=2.0)
directions = rays(xy, image.shape[1])
print(xy.shape, descriptors.shape)  # (800, 2) (800, 128)
~~~

- Supply a 2:1 grayscale uint8 array. Start with 1024 × 512. A flat image can return zero points. A nonzero mask permits centers and does not trim the patch.
- Pixel centers use OpenCV coordinates. Unit rays use right, down and forward axes. Descriptor rows already include square-root normalization. Use L2 matching.
- Base is the smoothing scale in equatorial pixels. To keep the angular patch size when doubling both image dimensions, double the base. The default is fixed-scale. Large viewpoint changes favor scale-adaptive alternatives.
- `extract_batch([image, ...])` takes several images of one size and returns, for each, pixel positions, unit rays, sizes, orientations, response strengths and descriptors.
- Sizes replaces base with several scales, for example `sizes=(2.0, 3.0)`. Each scale is searched on its own, and where two scales find the same spot the stronger point stays. `sizes="five"` names the setting of our own video pipeline: five scales from 2 to 5 pixels, meant for 1600 × 800 frames. The results on this page use one scale.
- Batch limits how many descriptors the Python code constructs together. The other versions ignore it.
- `device="cpu"` is the default. `device="python"` runs the readable reference and needs the extra `reference`. Only the reference takes pictures with an odd height.

From the command line, with the same defaults:

~~~bash
spherical-sift docs/buildings.png features.npz            # add --device cuda, --mask or --sizes
~~~

## All scales, as in the paper

`extract` finds keypoints of one size, or of a few given sizes. The paper *Revisiting spherical SIFT* compares ordinary SIFT with a version that searches all scales of standard SIFT. That version is written in Python only and needs the extra `reference`. It takes several seconds per picture:

~~~python
from spherical_sift import extract_multiscale

features = extract_multiscale(image, budget=800)
print(features.xy.shape, features.sizes.min(), features.sizes.max())
~~~

The folder [experiments](experiments/README.md) contains the code of the paper's experiments.

## Speed on the CPU

The C++ code uses all processors it may use, at most 16. Set `SPHERICAL_SIFT_THREADS` to change that. With at least as many pictures per call as threads, each thread takes whole pictures. Measured on an AMD Ryzen Threadripper 7970X (32 cores) while other programs kept about 25 of its 64 threads busy. Milliseconds for one picture per call: the median of the eight [test panoramas](docs/panoramas.txt), and in brackets the fastest and slowest of them.

| | One size, 800 points, 1024 × 512 | `sizes="five"`, 3,000 points, 1600 × 800 |
|---|---:|---:|
| Python reference | 696 (640–794) | 3,995 (2,515–4,319) |
| C++, 1 thread | 74 (69–79) | 441 (416–469) |
| C++, 8 threads | 14 (12–15) | 110 (102–117) |
| C++, 16 threads | 11 (9–11) | 77 (75–83) |

With 16 pictures per call and 16 threads it reaches 118 panoramas per second in the first setting and 22 in the second.

On 104 test pictures it found the same 83,200 points in the same order as the reference. 99% of the descriptors differ by less than 0.003 (they have length 1), and the largest difference is 0.13. That is with OpenCV 4.10. OpenCV 5 interpolates more finely, and the reference's own descriptors then change a little (99% by less than about 0.04). Repeat it with `python benchmarks/compare.py PANORAMA.jpg ... --threads 1 8 16 --out result.json`. The result is in [cpu.json](docs/cpu.json).

## Use the GPU

`extract(image, device="cuda")` computes the same points and descriptors with PyTorch and our own CUDA kernels. It needs an NVIDIA GPU, a PyTorch build with CUDA, and the CUDA toolkit: `nvcc` compiles the kernels on first use.

~~~bash
python -m pip install -e '.[cuda]'
python examples/roll.py docs/buildings.png --device cuda
~~~

If it stops with `unsupported GNU version`, your CUDA toolkit is older than your `g++`. That happens with the toolkit that Ubuntu 24.04 installs. Give `nvcc` an older compiler:

~~~bash
sudo apt install g++-12
export NVCC_CCBIN=/usr/bin/g++-12
~~~

Measured on an NVIDIA GeForce RTX 5090 (power limit 400 W) at 1024 × 512, one scale, up to 800 points, from pictures in main memory to features in main memory:

| Pictures per call | Panoramas per second, median (range) of 7 passes | GPU memory reserved by PyTorch |
|---:|---:|---:|
| 1 | 132 (128–139) | 0.7 GiB |
| 4 | 304 (300–307) | 0.9 GiB |
| 16 | 382 (377–384) | 1.6 GiB |

The first call takes 4 to 8 seconds more to build its tables, plus the time to compile once. On 104 test pictures the reference and the GPU found the same 83,200 points in the same order. Descriptors differ slightly: the median distance is 0.003 and 99% are below 0.033, but a few points with almost no preferred direction can get another orientation and a clearly different descriptor. See the [CUDA notes](docs/cuda.md).

## Where it helped

On [eight public panoramas](docs/panoramas.txt), across the same three rolls, the reference implementation recovered **699 of 728** source features whose true destinations lay within 15° of a pole. The C++ and the GPU version also recover 699 of 728. Ordinary SIFT (OpenCV, with RootSIFT descriptors) recovered **2 of 697**. SIFT on six rotated copies of the panorama recovered **423 of 691**; the paper's own comparison with this method is in [experiments](experiments/README.md). The detectors choose different points. Each image has at most 800. A correct match must pass mutual nearest neighbors, a ratio below 0.8 in both directions and angular error below 0.5°. Pass the eight original JPEGs to the roll example to repeat the comparison of ordinary and spherical SIFT.

## What happened in structure from motion?

The strongest result is under rotation. In a separate CPU test on [109 street panoramas](docs/streets.csv), extra verified matches did not consistently translate into registered frames. We used one equirectangular camera, exhaustive matching, stock mapper thresholds and the largest model in each of seven sequences.

| Front end | Features | Verified pairwise matches | Registered frames |
|---|---:|---:|---:|
| COLMAP SIFT on the panorama | 392,201 | 154,734 | 60 / 109 |
| Two rotated views with OpenCV | 351,256 | 130,730 | 70 / 109 |
| Fixed spherical RootSIFT | 590,446 | 210,903 | 53 / 109 |

These are single runs with a nominal 8,192 feature limit. Counts include repeated observations and possible matches on the vehicle. On two simulated camera paths all methods registered 12/12 images. Fixed spherical had longer mean tracks (8.21 and 7.87 versus 6.80 and 6.69 for COLMAP) and higher mean reprojection errors. Check [per-scene results](docs/results.csv) and [evaluation details](docs/evaluation.md) before choosing a front end.

~~~bash
python -m pip install -c docs/sfm.txt -e '.[sfm]'
python examples/reconstruct.py path/to/panoramas runs/stock --method default
python examples/reconstruct.py path/to/panoramas runs/two --method flip
python examples/reconstruct.py path/to/panoramas runs/sphere --method spherical
~~~

Use one directory of equally sized 2:1 images and a new output directory per run. Each produces a COLMAP database, any sparse models and a result.json file. Exhaustive matching grows quadratically with image count. Start with a short sequence. Check for stationary camera hardware near the bottom of the frame and inspect forward motion constraints if initialization fails.

## Develop and cite

The reference algorithm lives in [core.py](src/spherical_sift/core.py), the version for all scales in [multiscale.py](src/spherical_sift/multiscale.py), the fast CPU version in [native.cpp](src/spherical_sift/native.cpp), a single file without dependencies, and the GPU version in [cuda.py](src/spherical_sift/cuda.py) and [cuda.cu](src/spherical_sift/cuda.cu). Install with `-e '.[reference]'` and run `python -m unittest discover -s tests`. Tests that need a missing compiler, GPU or package are skipped. The [CUDA notes](docs/cuda.md) say how the GPU numbers were measured.

The method builds on SIFT by [Lowe (2004)](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), on SIFT on the sphere by [Cruz-Mota et al. (2012)](https://doi.org/10.1007/s11263-011-0505-4) and on RootSIFT by [Arandjelović and Zisserman (2012)](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf). See [Taira et al. (2015)](https://doi.org/10.2197/ipsjtcva.7.84) on rotated panoramas.

Please cite this repository: Kei Ishikawa, *Spherical RootSIFT*, 2026, https://github.com/kstoneriv3/spherical-sift.

[How to repeat the numbers](docs/numbers.md) says which results on this page this code gives and which came from research code.

The code is under the [MIT license](LICENSE), and a normal install brings no GPL package. (The OpenCV package that pip installs contains some LGPL libraries.) The optional extras `reference` and `experiments` install DUCC, which is under the GNU GPL version 2 or later. The patch in `experiments/sifts` changes a GPL program and is under the GNU GPL version 3 or later.

The example and illustration use [Modern Buildings 2](https://polyhaven.com/a/modern_buildings_2) from Poly Haven (CC0). The other panoramas in [panoramas.txt](docs/panoramas.txt) are also from Poly Haven (CC0). [streets.csv](docs/streets.csv) lists public street pictures by address, with their positions. They come from [IGN Panoramax](https://panoramax.ign.fr) under the [Etalab open license 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/), contributed by Immergis, Nassigny, Ecartip, Grand Lyon and Geovelo.
