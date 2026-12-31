"""Build prediction models from a controller's static scene and obstacle map."""

from copy import copy

import mujoco as mj
import numpy as np


def prediction_model(model, boxes=None):
    """Copy the model and apply sensed box corrections or disable obstacles.

    The robot and static box orientations stay fixed. MuJoCo does not rebuild
    its static bounding volumes after a position/size adjustment. Expand the
    world subtree by an upper bound on the displacement of any box corner.
    """
    sim = copy(model)
    padding = 0.0
    count = 0
    for i in range(sim.ngeom):
        name = sim.geom(i).name
        if not name.startswith("obstacle_"):
            continue
        if boxes is None:
            sim.geom_contype[i] = sim.geom_conaffinity[i] = 0
            continue
        count += 1
        box = boxes[int(name.split("_", 1)[1])]
        if sim.geom_bodyid[i] != 0 or sim.geom_type[i] != mj.mjtGeom.mjGEOM_BOX:
            raise ValueError("Expected a static obstacle box")
        half = (box["z_top"] - box["z_bottom"]) * 0.5
        size = np.array([*box["half_xy"], half])
        center = np.array([*box["center_xy"], box["z_bottom"] + half])
        delta = np.linalg.norm(sim.geom_pos[i] - center) + np.linalg.norm(sim.geom_size[i] - size)
        padding = max(padding, delta)
        sim.geom_pos[i] = center
        sim.geom_size[i] = size
        sim.geom_aabb[i, 3:] = size
        sim.geom_rbound[i] = np.linalg.norm(size)
    if boxes is not None and count != len(boxes):
        raise ValueError("Obstacle map and model disagree")
    if padding:
        root = sim.body_bvhadr[0]
        sim.bvh_aabb[root : root + sim.body_bvhnum[0], 3:] += padding
    return sim
