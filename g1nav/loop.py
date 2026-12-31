"""Transport format for pose holds and gait schedules."""

import math

import numpy as np


def _yaw(quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_matrix(q):
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def tilt_of(q):
    return math.acos(max(-1.0, min(1.0, float(quat_matrix(q)[2, 2]))))


def stand_plan(q36, frames=50):
    """`q36` held for `frames`, zero joint velocity."""
    q = np.repeat(np.asarray(q36, dtype=np.float64)[None], frames, 0)
    rot = np.repeat(quat_matrix(q36[3:7])[None], frames, 0)
    return {
        "qpos": q,
        "rotation": rot,
        "joint_velocity": np.zeros((frames, 29)),
        "stand": True,
        "choice": -1,
        "rule": "stand",
        "chosen_clearance_m": None,
        "clearance_m": [],
    }
