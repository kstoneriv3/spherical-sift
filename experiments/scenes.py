"""The panoramas and the simulated camera: rotations, translations and true positions.

python scenes.py          download the 35 public panoramas (Poly Haven, CC0) into data/panoramas"""

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

DATA = Path(__file__).parent / "data"
WIDTH, HEIGHT = 1024, 512
ROOM = 10  # side of the cube on whose inside the panorama is painted

# The position in this list is the scene number, which seeds the random rotations.
DEVELOPMENT = """kiara_1_dawn modern_buildings_2 photo_studio_01 potsdamer_platz rosendal_park_sunset
shanghai_bund studio_small_08 venice_sunset""".split()
FURTHER = """aarfontein_pan abandoned_bakery abandoned_church abandoned_factory_canteen_01 abandoned_greenhouse
abandoned_hopper_terminal_01 abandoned_parking abandoned_pathway abandoned_slipway abandoned_tank_farm_01
adams_place_bridge aerodynamics_workshop""".split()
# Drawn at random from the same source. Tested only after the method was fixed.
NEW = """ehingen_hillside_02 straw_rolls_field_01 park_parking white_studio_05 mossy_forest ingwe_beach_dawn
old_tree_in_city_park abandoned_construction kiara_4_mid-morning quadrangle_cloudy cloud_layers
little_paris_under_tower aviation_museum_hill white_home_studio zavelstein""".split()
NAMES = dict(enumerate(DEVELOPMENT + FURTHER)) | dict(enumerate(NEW, 24))
ABLATION_SCENES = range(20)
LAYOUT_SCENES = range(8, 20)
COMPARISON_SCENES = range(24, 39)


class Pose(NamedTuple):
    """A camera. The rows of rotation are its right, down and forward axes in the room."""

    rotation: np.ndarray
    depth: float | None = None  # distance from the rear wall, or None for a panorama that is not in a room


class Pair(NamedTuple):
    kind: str
    first: str  # names of two poses
    second: str


UPRIGHT = {"center": Pose(np.eye(3)), "room": Pose(np.eye(3), 1)}


def rolls():
    """The camera rolls about its forward axis."""
    poses = UPRIGHT | {f"roll{a}": Pose(Rotation.from_euler("z", a, degrees=True).as_matrix()) for a in (30, 60, 90)}
    return poses, [Pair("rotation", "center", f"roll{a}") for a in (30, 60, 90)]


def rolls_and_translations():
    """Rolls, and translations by 1/10 and 3/10 of the room with a heading change of 30 degrees and a roll."""
    poses, pairs = rolls()
    for tenths in (1, 3):
        for a in (30, 90):
            name = f"move{tenths}_roll{a}"
            poses[name] = Pose(Rotation.from_euler("yz", (30, a), degrees=True).as_matrix(), 1 + tenths)
            pairs.append(Pair(f"translation {tenths}/10", "room", name))
    return poses, pairs


def random_rotations(scene):
    """Six rotations, and three with each translation: a random heading and a tilt of 15 to 90 degrees."""
    poses, pairs = dict(UPRIGHT), []
    for seed, (kind, count, depth) in enumerate(
        (("rotation", 6, None), ("translation 1/10", 3, 2), ("translation 3/10", 3, 4))
    ):
        rng = np.random.default_rng([20270101, scene, seed])
        tilt = np.deg2rad(15 + 75 * (rng.permutation(count) + rng.random(count)) / count)
        axis = np.deg2rad(rng.uniform(0, 360, count))
        heading = rng.uniform(0, 360, count)
        for i in range(count):
            tip = Rotation.from_rotvec(tilt[i] * np.array([np.cos(axis[i]), 0, np.sin(axis[i])]))
            turn = Rotation.from_euler("y", heading[i], degrees=True)
            name = f"{kind} {i}"
            poses[name] = Pose((tip * turn).as_matrix(), depth)
            pairs.append(Pair(kind, "center" if depth is None else "room", name))
    return poses, pairs


def heading_of_scene(scene):
    """Random angle about the vertical axis by which the panorama is rotated in all pictures of a scene."""
    if scene < 20:
        return np.random.default_rng(20261231).uniform(0, 360, 20)[scene]
    return np.random.default_rng([20270101, scene, 9]).uniform(0, 360)


def rays(xy, width):
    lon, lat = ((xy + 0.5) * (2 * np.pi / width) - [np.pi, np.pi / 2]).T
    return np.column_stack((np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)))


def pixels(v, width):
    lon, lat = np.arctan2(v[..., 0], v[..., 2]), np.arctan2(v[..., 1], np.hypot(v[..., 0], v[..., 2]))
    xy = np.stack((lon, lat), -1) * (width / (2 * np.pi)) + [width / 2 - 0.5, width / 4 - 0.5]
    xy[..., 1] = xy[..., 1].clip(0, width // 2 - 1)
    return xy.astype("f")


def wall(v, depth):
    """Point of the wall that a ray meets, seen from a camera at this depth. The origin is the room's center."""
    camera = np.array([0.0, 0.0, depth - ROOM / 2])
    distance = (np.where(v >= 0, ROOM / 2, -ROOM / 2) - camera) / np.where(v == 0, 1e-30, v)
    return camera + v * distance.min(-1, keepdims=True)


def true_rays(first, second, v):
    """Where the points that the first camera sees along the rays v appear in the second camera."""
    x = v @ first.rotation
    if first.depth is not None:
        x = wall(x, first.depth) - [0, 0, second.depth - ROOM / 2]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ second.rotation.T


def original(scene):
    file = DATA / "panoramas" / f"{NAMES[scene]}.png"
    image = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"{file} is missing. Run python scenes.py first")
    return image


def render(panorama, pose, heading):
    """Draw the picture from the large original, averaging 4 x 4 samples per pixel."""
    w, rows = 4 * WIDTH, 128
    out = np.empty((HEIGHT, WIDTH), "B")
    for y in range(0, 4 * HEIGHT, rows):
        xy = np.indices((rows, w))[::-1].reshape(2, -1).T + [0, y]
        v = rays(xy, w) @ pose.rotation
        if pose.depth is not None:
            v = wall(v, pose.depth)
        source = pixels(v, w).reshape(rows, w, 2)
        source[..., 0] += heading * w / 360
        tile = cv2.remap(panorama, source, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        out[y // 4 : (y + rows) // 4] = cv2.resize(tile, (WIDTH, rows // 4), interpolation=cv2.INTER_AREA)
    return out


def download():
    def get(url):
        request = urllib.request.Request(url, headers={"User-Agent": "spherical-sift experiments"})
        return urllib.request.urlopen(request, timeout=300).read()

    (DATA / "panoramas").mkdir(parents=True, exist_ok=True)
    for name in NAMES.values():
        file = DATA / "panoramas" / f"{name}.png"
        if file.exists():
            continue
        info = json.loads(get(f"https://api.polyhaven.com/files/{name}"))["tonemapped"]
        data = get(info["url"])
        if hashlib.md5(data).hexdigest() != info["md5"]:
            raise ValueError(f"Damaged download: {name}")
        image = cv2.imdecode(np.frombuffer(data, "B"), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(file), cv2.resize(image, (4 * WIDTH, 4 * HEIGHT), interpolation=cv2.INTER_AREA))
        print(name, flush=True)


if __name__ == "__main__":
    download()
