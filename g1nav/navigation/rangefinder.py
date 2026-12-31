"""Batch the head camera and spherical scanner into a single MuJoCo query."""

import mujoco as mj
import numpy as np

from g1nav.hl_clean.sensors import CAMERA, LIDAR, Rig, Scan

RAYS = np.vstack((CAMERA.reshape(-1, 3), LIDAR.reshape(-1, 3)))
LENGTH = np.linalg.norm(RAYS, axis=1)
UNIT = RAYS / LENGTH[:, None]
SPLIT = CAMERA.shape[0] * CAMERA.shape[1]


class Rangefinder(Rig):
    def __init__(self, model, mode="both"):
        super().__init__(model, mode)
        self.ids = np.empty(len(UNIT), np.int32)
        self.dist = np.empty(len(UNIT))
        self.rays = np.empty_like(UNIT)

    def observe(self, q):
        if self.mode != "both":
            return super().observe(q)
        d = self.data
        d.qpos[:] = q
        mj.mj_fwdPosition(self.model, d)
        rot = d.xmat[self.torso].reshape(3, 3).copy()
        origin = d.xpos[self.torso] + rot @ np.array([0.075, 0, 0.395])
        np.matmul(UNIT, rot.T, out=self.rays)
        mj.mj_multiRay(
            self.model,
            d,
            origin,
            self.rays.ravel(),
            self.mask,
            True,
            self.torso,
            self.ids,
            self.dist,
            None,
            len(UNIT),
            8.0,
        )
        invalid = (
            (self.ids < 0) | (self.model.geom_bodyid[self.ids] != 0) | (self.dist < 0.06) | (self.dist > 8)
        )
        self.dist[invalid] = np.nan
        # Axial pinhole depth and radial LiDAR ranges retain the original
        # calibration. Each returned frame owns its data across later calls.
        sample = (self.dist / LENGTH).astype(np.float32)
        self.frames += 1
        return Scan(
            origin, rot, sample[:SPLIT].reshape(CAMERA.shape[:2]), sample[SPLIT:].reshape(LIDAR.shape[:2])
        )
