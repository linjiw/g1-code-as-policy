"""Plan a narrow passage with the measured stance at the end of the entry brake."""

from itertools import islice
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from g1nav.hl.gait import DT, direction, smooth
from g1nav.hl_clean.schedule import adjust

from .library import Corridor, recovery


def preview_config(ctrl):
    return SimpleNamespace(
        KP_MJ=ctrl.kp, KD_MJ=ctrl.kd, EFFORT_MJ=ctrl.effort, explicit=True, near=ctrl.near, arms=ctrl.arms
    )


def stance(ctrl, state, yaw):
    mj.mj_kinematics(ctrl.m, state)
    feet = ctrl.foot_ids
    rot = state.xmat[feet].reshape(2, 3, 3)
    soles = state.xpos[feet] + 0.035 * (rot[:, :, 0] - rot[:, :, 2])
    return soles[:, :2].mean(0) - 0.034 * direction(yaw), soles


def candidates(corridor, soles, state):
    for g in corridor.options():
        recovery.Policy.align(g, soles, state)
        if hasattr(g, "twist"):
            # Avoid untwisting the torso while stepping wide out of a
            # bottleneck. Bring the shoulders back slowly over two swings.
            earlier = np.maximum(0, np.arange(len(g.twist)) - 27)
            g.twist = gaussian_filter1d(np.maximum(g.twist, g.twist[earlier]), 7)
        yield g


def smooth_exit(g, corridor):
    """Hold the shoulders in profile and limit lateral speed after the last stone."""
    if not hasattr(g, "twist"):
        return
    xy = (g.feet[0][:, :, :2].mean(1) - corridor.start) @ corridor.rot.T
    gap = np.minimum(xy[:, 1] - corridor.bounds[0], corridor.bounds[1] - xy[:, 1])
    ticks = np.arange(len(xy))
    profile = smooth((0.53 - gap) / 0.135) * smooth(ticks / 48)
    g.twist = gaussian_filter1d(np.maximum(profile, profile[np.maximum(0, ticks - 41)]), 10)
    past = np.flatnonzero(xy[:, 0] > corridor.hi - 0.08)
    if not past.size:
        return
    k = past[0]
    # Blend the existing ease-in/out towards constant velocity in swing
    # coordinates. Displacement is zero on entry and at the last foothold.
    counts = g.moving.cumsum(0)
    u = np.clip((counts - counts[k]) / np.maximum(1, counts[-1] - counts[k]), 0, 1)
    offset = 0.64 * (u - smooth(u)) * (xy[-1, 1] - xy[k, 1])
    adjust(g, offset[:, :, None] * corridor.rot[1])


def ordered(corridor, soles, state, implicit):
    paths = candidates(corridor, soles, state)
    if not implicit:
        yield from islice(paths, 9)
        return
    # Each graph route comes with two swing durations. Try its faster
    # realization first, subject to the same complete collision forecast.
    for _ in range(5):
        pair = list(islice(paths, 2))
        if not pair:
            break
        for g in sorted(pair, key=lambda item: len(item.loads)):
            smooth_exit(g, corridor)
            yield g


def traverse(track, model, state, goal, yaw, budget, nominal=None):
    boxes = track.boxes
    if not any(b["z_top"] > 1.6 for b in boxes):
        return None
    start, soles = stance(track.ctrl, state, yaw)
    corridor = Corridor(start, yaw, goal, boxes)
    if corridor.lo < 0.80 or corridor.end[0] - corridor.hi < 0.4:
        return None
    c = track.c if hasattr(track, "c") else preview_config(track.ctrl)
    if nominal is not None:
        # Restrict the expensive graph search to compromised support.
        hit = recovery.forecast(model, c, state, nominal)
        if np.isinf(hit.tick):
            feet = nominal.feet[0]
            points = (feet[:, :, :2][~nominal.moving] - start) @ corridor.rot.T
            gap = corridor.stones.clearance(points[::5], (0.111, 0.044))
            if gap.min() > 0.008:
                return None

    for g in ordered(corridor, soles, state, nominal is None):
        if (len(g.loads) - 70) * DT > budget:
            continue
        if np.isinf(recovery.forecast(model, c, state, g).tick):
            return g
    return None
