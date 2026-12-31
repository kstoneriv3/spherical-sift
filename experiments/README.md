# Code of the experiments in "Revisiting spherical SIFT"

This folder computes the matching results of the paper from public panoramas.

| In the paper | Command | Scenes |
|---|---|---|
| Table 1 and Appendix D (ablation study) | `python run.py ablation`, `python tables.py ablation` | 20 |
| Figure 4, Table 2 and Appendix G (comparison of the methods) | `python run.py comparison`, `python tables.py comparison` | 15 |
| Appendices E and F (number of views, scales) | `python run.py layouts`, `python tables.py layouts` | 12 |

`run.py` saves one file per scene in `data/results` and continues where it stopped. `--jobs 8` works on eight scenes at once. `tables.py` prints the tables and draws the figures into `data/figures`.

## Install

From the top folder of this repository, in a Python environment:

~~~bash
python -m pip install -e '.[experiments]'
sudo apt install octave patch
cd experiments
python scenes.py     # downloads 35 panoramas from Poly Haven (CC0)
sifts/get.sh         # downloads SIFTS 1.1, the program of Cruz-Mota et al., and applies our changes
~~~

The numbers in the paper come from OpenCV 4.10. OpenCV 5 interpolates slightly differently, and in our check of one scene per experiment the scores changed by at most 1.3 percentage points. To repeat them exactly, run `python -m pip install opencv-python-headless==4.10.0.84`.

Set the variable `OCTAVE` if the command is not called `octave`. `layouts` does not need Octave.

With one process per scene on a desktop computer, one scene took about 1 minute for `ablation`, 5 to 10 minutes for `comparison` and 10 to 12 minutes for `layouts`. No GPU is used.

## Files

| File | Content |
|---|---|
| [multiscale.py](../src/spherical_sift/multiscale.py) | Our method at all scales, with the search that all methods share |
| [scenes.py](scenes.py) | Panoramas, simulated camera, true positions |
| [planes.py](planes.py) | Ordinary SIFT on the panorama, on rotated copies and on perspective views |
| [methods.py](methods.py) | All methods with one interface, the earlier search and the orientation histogram |
| [cruz_mota.py](cruz_mota.py) | The method of Cruz-Mota et al. and the ablation |
| [matching.py](matching.py) | Matching and scoring |
| [run.py](run.py), [tables.py](tables.py) | The experiments, and their tables and figures |

## The program of Cruz-Mota et al.

We do not distribute SIFTS 1.1. `sifts/get.sh` downloads it from its author's page. [ours.patch](sifts/ours.patch) adds switches for our three modifications and an argument for the contrast threshold, and replaces two slow loops. Without the new arguments the program computes what it did before. The blur on the sphere comes from ducc0 instead of the YAW toolbox.

SIFTS is free software under the GNU General Public License, version 3 or later. `ours.patch` contains lines of it, so the patch is under the same license and not under the MIT license of the rest of this repository.

## Not included

- The reconstructions in simulated rooms (Appendix H). [reconstruct.py](../examples/reconstruct.py) runs the street reconstructions with default settings.
- The histogram with five changes and the numbers of the earlier tests in Appendix D.
- The count for COLMAP's SIFT in the introduction and the drawings of Figures 1 to 3 and 5.
