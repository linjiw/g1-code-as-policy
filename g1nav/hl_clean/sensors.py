"""Head-mounted pinhole depth and scanning LiDAR for the static MuJoCo arena.

The sensor boundary supplies unlabelled metric measurements. The point
projector can also consume a recorded or external scan with the same intrinsics.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

MODES = ("both", "depth", "lidar")


def pinhole(height=36, width=52, hfov_deg=88):
    focal = width / (2 * np.tan(np.radians(hfov_deg) / 2))
    y, x = np.indices((height, width))
    return np.stack([np.ones_like(x), ((width - 1) / 2 - x) / focal, ((height - 1) / 2 - y) / focal], axis=-1)


def beams(rings=24, samples=128):
    elev, az = np.meshgrid(
        np.radians(np.linspace(-48, 40, rings)),
        np.linspace(-np.pi, np.pi, samples, endpoint=False),
        indexing="ij",
    )
    return np.stack([np.cos(az) * np.cos(elev), np.sin(az) * np.cos(elev), np.sin(elev)], axis=-1)


CAMERA = pinhole()
LIDAR = beams()


@dataclass
class Scan:
    origin: np.ndarray
    rotation: np.ndarray
    depth_m: np.ndarray | None = None
    lidar_m: np.ndarray | None = None

    def world(self):
        """Project axial camera depths and radial LiDAR ranges into odometry coordinates."""
        clouds = []
        for image, rays in [(self.depth_m, CAMERA), (self.lidar_m, LIDAR)]:
            if image is None:
                continue
            if image.shape != rays.shape[:2]:
                raise ValueError("measurement dimensions do not match intrinsics")
            good = np.isfinite(image) & (image > 0)
            cloud = rays[good] * image[good, None]
            clouds.append(cloud @ self.rotation.T + self.origin)
        return np.vstack(clouds) if clouds else np.empty((0, 3))


class Rig:
    def __init__(self, model, mode="both"):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.model = model
        self.data = mj.MjData(model)
        self.torso = model.body("torso_link").id
        self.mask = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        self.frames = 0

    def _ranges(self, basis, origin, rotation):
        vec = basis.reshape(-1, 3)
        length = np.linalg.norm(vec, axis=1)
        directions = (vec / length[:, None]) @ rotation.T
        n = len(vec)
        ids = np.empty(n, np.int32)
        dist = np.empty(n)
        mj.mj_multiRay(
            self.model,
            self.data,
            origin,
            directions.ravel(),
            self.mask,
            True,
            self.torso,
            ids,
            dist,
            None,
            n,
            8.0,
        )
        # Self-occlusion leaves a missing sample. Discard segmentation before projection.
        invalid = (ids < 0) | (self.model.geom_bodyid[ids] != 0) | (dist < 0.06) | (dist > 8)
        dist[invalid] = np.nan
        return (dist / length).reshape(basis.shape[:2]).astype(np.float32)

    def observe(self, q):
        """Render at the current pose without stepping or writing the scored plant."""
        d = self.data
        d.qpos[:] = q
        mj.mj_fwdPosition(self.model, d)
        rot = d.xmat[self.torso].reshape(3, 3).copy()
        origin = d.xpos[self.torso] + rot @ np.array([0.075, 0, 0.395])
        self.frames += 1
        return Scan(
            origin,
            rot,
            self._ranges(CAMERA, origin, rot) if self.mode != "lidar" else None,
            self._ranges(LIDAR, origin, rot) if self.mode != "depth" else None,
        )


class Strip:
    """Fuse returns in a corridor about a candidate strip until the last two footsteps."""

    def __init__(self, center, normal, heading):
        self.center = center
        self.normal = normal
        self.heading = heading
        self.near = np.inf
        self.far = -np.inf
        self.height = 0.0
        self.hits = 0

    def add(self, points):
        delta = points[:, :2] - self.center
        along = delta @ self.normal
        side = delta @ np.array([-self.normal[1], self.normal[0]])
        z = points[:, 2]
        inside = (abs(side) < 0.24) & (abs(along) < 0.45) & (z > 0.035) & (z < 0.205)
        if inside.any():
            self.near = min(self.near, float(along[inside].min()))
            self.far = max(self.far, float(along[inside].max()))
            self.height = max(self.height, float(z[inside].max()))
            self.hits += int(inside.sum())

    def correction(self, stop):
        if self.hits < 8 or self.near > -0.05 or self.far < 0.05:
            return None
        cosine = min(1.0, self.heading @ self.normal)
        # Account for the leading knee and the more exposed foot at oblique takeoff.
        setback = 0.19 + 0.16 * self.height + 0.155 * np.sqrt(1 - cosine**2)
        gap = self.near - (stop - self.center) @ self.normal
        return float(np.clip((gap - setback) / cosine, -0.016, 0.016))
