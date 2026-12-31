"""Prepare the pinned Unitree G1 MJCF and collision meshes in the user's cache."""

import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "dd4fa6866e523ad61324f658d63736e4eda3a6e4"
BASE = f"https://raw.githubusercontent.com/unitreerobotics/unitree_ros/{REVISION}"
DESCRIPTION = "robots/g1_description"
LICENSE = "84aac59fd3246e3ddc49d1387644e8fcf43b0def4f0b9fe687f372e90446df2d"
MJCF = "599a3f3e55f92543a404944cd0501f8fbcba57a57210d1a1e42ef45839768c84"
ADAPTED = "f0830187557bb5b6f011e1941dac8b53c601f8645df84087778f231c3e15fc6a"
MESHES = {
    "head_link.STL": "d297328b3569fc85074355e76cba6c889d19de5361224bcd3c5b8ce82e13b9b6",
    "left_ankle_pitch_link.STL": "d49e3abc6f5b12e532062cd575b87b5ef40cd2a3fc18f54a1ca5bba4f773d51d",
    "left_ankle_roll_link.STL": "c4092af943141d4d9f74232f3cfa345afc6565f46a077793b8ae0e68b39dc33f",
    "left_elbow_link.STL": "fa752198accd104d5c4c3a01382e45165b944fbbc5acce085059223324e5bed3",
    "left_hip_pitch_link.STL": "4725168105ee768ee31638ef22b53f6be2d7641bfd7cfefe803488d884776fa4",
    "left_hip_roll_link.STL": "91f25922ee8a7c3152790051bebad17b4d9cd243569c38fe340285ff93a97acf",
    "left_hip_yaw_link.STL": "a16d88aa6ddac8083aa7ad55ed317bea44b1fa003d314fba88965b7ed0f3b55b",
    "left_knee_link.STL": "8d92b9e3d3a636761150bb8025e32514c4602b91c7028d523ee42b3e632de477",
    "left_rubber_hand.STL": "cff2221a690fa69303f61fce68f2d155c1517b52efb6ca9262dd56e0bc6e70fe",
    "left_shoulder_pitch_link.STL": "f0d1cfd02fcf0d42f95e678eeca33da3afbcc366ffba5c052847773ec4f31d52",
    "left_shoulder_roll_link.STL": "fb9df21687773522598dc384f1a2945c7519f11cbc8bd372a49170316d6eee88",
    "left_shoulder_yaw_link.STL": "1aa97e9748e924336567992181f78c7cd0652fd52a4afcca3df6b2ef6f9e712e",
    "left_wrist_pitch_link.STL": "b251d8e05047f695d0f536cd78c11973cfa4e78d08cfe82759336cc3471de3a9",
    "left_wrist_roll_link.STL": "edc387c9a0ba8c2237e9b296d32531426fabeb6f53e58df45c76106bca74148c",
    "left_wrist_yaw_link.STL": "83f8fb3a726bf9613d65dd14f0f447cb918c3c95b3938042a0c9c09749267d3b",
    "logo_link.STL": "8571a0a19bc4916fa55f91449f51d5fdefd751000054865a842449429d5f155b",
    "pelvis.STL": "5ba6bbc888e630550140d3c26763f10206da8c8bd30ed886b8ede41c61f57a31",
    "pelvis_contour_link.STL": "5cc5c2c7a312329e3feeb2b03d3fc09fc29705bd01864f6767e51be959662420",
    "right_ankle_pitch_link.STL": "15be426539ec1be70246d4d82a168806db64a41301af8b35c197a33348c787a9",
    "right_ankle_roll_link.STL": "4b66222ea56653e627711b56d0a8949b4920da5df091da0ceb343f54e884e3a5",
    "right_elbow_link.STL": "1be925d7aa268bb8fddf5362b9173066890c7d32092c05638608126e59d1e2ab",
    "right_hip_pitch_link.STL": "e4f3c99d7f4a7d34eadbef9461fc66e3486cb5442db1ec50c86317d459f1a9c6",
    "right_hip_roll_link.STL": "4c254ef66a356f492947f360dd931965477b631e3fcc841f91ccc46d945d54f6",
    "right_hip_yaw_link.STL": "e479c2936ca2057e9eb2f7dff6c189b7419d7b8484dea0b298cbb36a2a6aa668",
    "right_knee_link.STL": "63c4008449c9bbe701a6e2b557b7a252e90cf3a5abcf54cee46862b9a69f8ec8",
    "right_rubber_hand.STL": "99533b778bca6246144fa511bb9d4e555e075c641f2a0251e04372869cd99d67",
    "right_shoulder_pitch_link.STL": "24cdb387e0128dfe602770a81c56cdce3a0181d34d039a11d1aaf8819b7b8c02",
    "right_shoulder_roll_link.STL": "962b97c48f9ce9e8399f45dd9522e0865d19aa9fd299406b2d475a8fc4a53e81",
    "right_shoulder_yaw_link.STL": "a0b76489271da0c72461a344c9ffb0f0c6e64f019ea5014c1624886c442a2fe5",
    "right_wrist_pitch_link.STL": "d22f8f3b3127f15a63e5be1ee273cd5075786c3142f1c3d9f76cbf43d2a26477",
    "right_wrist_roll_link.STL": "a7ee9212ff5b94d6cb7f52bb1bbf3f352194d5b598acff74f4c77d340c5b344f",
    "right_wrist_yaw_link.STL": "bc9dece2d12509707e0057ba2e48df8f3d56db0c79410212963a25e8a50f61a6",
    "torso_link.STL": "e96d023f0368a4e3450b86ca5d4f10227d8141156a373e7da8cb3c93266523e0",
    "waist_roll_link.STL": "34f0aa73f41131230be4d25876c944fdf6c24d62553f199ff8b980c15e8913df",
    "waist_support_link.STL": "1fae9e1bb609848a1667d32eed8d6083ae443538a306843056a2a660f1b2926a",
    "waist_yaw_link.STL": "2883f20e03f09b669b5b4ce10677ee6b5191c0934b584d7cbaef2d0662856ffb",
}


def _valid(target, digest):
    return target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest


def _install(target, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {target.name}")
    # Other demo processes can read the cache while this worker is filling it.
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, target)


def _fetch(relative, target, digest):
    if _valid(target, digest):
        return
    url = f"{BASE}/{relative}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as stream:
                data = stream.read(8 * 1024 * 1024)
            break
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not download {url}. See ROBOT.md for offline setup.") from exc
            time.sleep(2**attempt)
    _install(target, data, digest)


def _hand_contacts(xml):
    # Keep both visual geoms. Add matching collision geoms with the same poses
    # so hand contact counts in MuJoCo, including on the way under a lintel.
    source = xml.replace(b'meshdir="meshes"', b'meshdir="g1_meshes"')
    lines = []
    for line in source.splitlines(keepends=True):
        lines.append(line)
        if b'rubber_hand"/>' in line:
            lines.append(line.replace(b' contype="0" conaffinity="0" group="1" density="0"', b""))
    return b"".join(lines)


@lru_cache(maxsize=1)
def _prepare(directory):
    mesh_dir = directory / "g1_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    _fetch("LICENSE", directory / "LICENSE", LICENSE)
    xml = directory / "g1_29dof.xml"
    if not _valid(xml, ADAPTED):
        source = directory / "upstream.xml"
        _fetch(f"{DESCRIPTION}/g1_29dof.xml", source, MJCF)
        _install(xml, _hand_contacts(source.read_bytes()), ADAPTED)

    def fetch_mesh(name):
        _fetch(f"{DESCRIPTION}/meshes/{name}", mesh_dir / name, MESHES[name])

    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(fetch_mesh, MESHES))
    return directory


def robot_dir():
    """Fetch on first use and verify the assets once per process."""
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return _prepare(Path(root) / "g1-code-as-policy" / REVISION)


if __name__ == "__main__":
    print(robot_dir())
