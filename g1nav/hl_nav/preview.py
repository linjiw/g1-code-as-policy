"""Repair placements that lead to predicted contact in a field of low obstacles."""

from copy import deepcopy

import mujoco as mj
import numpy as np

from g1nav.hl.gait import smooth
from g1nav.hl_clean.schedule import adjust
from g1nav.hl_rooms.stack import Balance

from .footholds import tracks


def forecast(ctrl, q, v, gait, tick, end):
    m = ctrl.m
    ghost = Balance(m, ctrl.kp, ctrl.kd)
    ghost.near = ctrl.near.copy()
    ghost.arms = ctrl.arms.copy()
    ghost.guarded = 0
    d = mj.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = v
    kd = 0.0 if m.dof_damping[6] > 0.0 else ctrl.kd
    ids = {i for i in range(m.ngeom) if m.geom_bodyid[i] == 0 and m.geom(i).name.startswith("obstacle_")}
    for k in range(tick, end):
        u = ghost.control(d.qpos, d.qvel, gait, k)
        for _ in range(4):
            tau = ctrl.kp * (u - d.qpos[7:]) - kd * d.qvel[6:]
            d.ctrl[:] = np.clip(tau, -ctrl.effort, ctrl.effort)
            mj.mj_step(m, d)
            if d.qpos[2] < 0.44 or d.qpos[4] ** 2 + d.qpos[5] ** 2 > 0.145:
                return k, None, None
            for c in d.contact:
                i, j = c.geom
                if i in ids:
                    i, j = j, i
                if j in ids:
                    name = m.body(m.geom_bodyid[i]).name
                    if not ("knee" in name or "ankle" in name):
                        return k, None, None
                    return k, int(name.startswith("right")), m.geom_pos[j, :2].copy()
    return end, None, None


def repair(ctrl, q, v, gait, tick):
    end, along, side = gait.sweep
    k, foot, box = forecast(ctrl, q, v, gait, tick, end)
    if foot is None:
        return
    # Try another track topology without changing the established stride clock.
    # Resample the lateral targets along each foot's progress.
    alternative = tracks(*gait.other_map)
    if alternative is not None:
        other = deepcopy(gait)
        offsets = np.zeros((len(gait.loads), 2, 2))
        for j in range(2):
            a = gait.feet[0][:, j, :2]
            b = alternative.feet[0][:, j, :2]
            axis, indices = np.unique(b @ along, return_index=True)
            gap = np.interp(a @ along, axis, b[indices] @ side) - a @ side
            offsets[:, j, :] = np.outer(gap * smooth((np.arange(len(a)) - tick) / 40), side)
        adjust(other, offsets)
        result = forecast(ctrl, q, v, other, tick, end)
        if result[0] > k + 18 and (result[1] is not None or result[0] == end):
            k, foot, box = result
            gait.__dict__.update(other.__dict__)
            if foot is None:
                return
    # Adjust a support interval while keeping its longitudinal timing.
    for _ in range(4):
        soles = gait.feet[0][:, foot, :2]
        sign = np.sign((soles[k] - box) @ side)
        x = (soles - box) @ along
        weight = smooth((0.47 - abs(x)) / 0.31) * smooth((np.arange(len(x)) - tick) / 40)
        backup = None
        for amount in [0.023, 0.043, -0.018]:
            trial = deepcopy(gait)
            change = np.zeros((len(x), 2, 2))
            change[:, foot, :] = np.outer(weight, side * amount * sign)
            adjust(trial, change)
            res = forecast(ctrl, q, v, trial, tick, end)
            if res[0] > k and (res[1] is not None or res[0] == end):
                if backup is None or res[0] > backup[0][0]:
                    backup = res, trial
            if res[0] > k + 28:
                break
        if backup is None:
            return
        (k, foot, box), trial = backup
        gait.__dict__.update(trial.__dict__)
        if foot is None:
            return
