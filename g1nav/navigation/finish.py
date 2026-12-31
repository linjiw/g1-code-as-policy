"""Shape the last swings using a predicted pelvis pose and obstacle clearance."""

from copy import deepcopy

import mujoco as mj
import numpy as np
from scipy.ndimage import grey_opening

from g1nav.hl.gait import direction, reference, smooth
from g1nav.hl_clean.schedule import adjust
from g1nav.hl_nav.policy import Balance
from g1nav.hl_rooms.route import Field


def exit_crouch(g, boxes, advance=9):
    """Unload a deep squat progressively while clearing the trailing edge."""
    pose = g.posture[0]
    roofs = [b for b in boxes if 0.55 < b["z_bottom"] < 0.92]
    if pose[:, 0].min() > 0.53 or not roofs:
        return
    foot = g.feet[0][:, :, :2].mean(1)
    roof = Field(roofs)
    gap = roof.query(foot)[0].min(1)
    active = np.where(gap < 0.045)[0]
    if not len(active) or gap[-1] < 0.4:
        return
    # Reduce forward pitch under the beam before unloading the squat.
    support = smooth((0.60 - pose[:, 0]) / 0.08) * smooth((np.arange(len(pose)) - active[0] + 82) / 58)
    support *= smooth(np.arange(len(pose)) / 45)
    pose[:, [0, 1, 3]] += support[:, None] * np.array([-0.011, -0.010, -0.0072])
    rise = smooth((np.arange(len(pose)) - active[-1] + advance) / 53)
    w = rise * smooth((0.60 - pose[:, 0]) / 0.10)
    pose[:, [0, 1, 3]] += w[:, None] * ([0.57, 0.56, 0.405] - pose[:, [0, 1, 3]])
    g.posture = reference(pose)


def settle(g, boxes, goal):
    """Only a crowded destination needs a second look at the terminal support."""
    if not hasattr(g, "feet") or len(boxes) < 10 or not g.moving.any():
        return
    field = Field(boxes)
    if field.query(goal[None])[0][:, field.solid].min(initial=1) > 0.16:
        return
    g.arrival_goal = goal.copy()


def approach(tracker, g, tick, *, implicit=True):
    """Preview alternative approach poses from a recent double support."""
    if not hasattr(g, "arrival_goal") or tick < 0 or tick >= len(g.loads) or g.moving[tick].any():
        return
    if len(g.loads) - tick > (317 if implicit else 222):
        return
    goal = g.arrival_goal
    # A long stride can put the last 317 ticks several metres from the
    # destination. Keep the review pending until the feet are within reach.
    if implicit and np.linalg.norm(g.feet[0][tick, :, :2].mean(0) - goal) > 1.4:
        return
    del g.arrival_goal
    m = tracker.ctrl.m
    d = mj.MjData(m)
    ctrl = tracker.ctrl
    obstacles = np.array([m.geom(i).name.startswith("obstacle_") for i in range(m.ngeom)])

    def evaluate(candidate):
        ghost = Balance(m, ctrl.kp, ctrl.kd)
        ghost.near, ghost.arms, ghost.guarded = ctrl.near.copy(), ctrl.arms.copy(), 0
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = tracker.pred.qpos, tracker.pred.qvel
        closest = 5.0
        recent = []
        for j in range(tick, len(candidate.loads) - 2):
            u = ghost.control(d.qpos, d.qvel, candidate, j)
            u = elbows(u, candidate, j)
            for _ in range(4):
                torque = ctrl.kp * (u - d.qpos[7:])
                if not implicit:
                    torque -= ctrl.kd * d.qvel[6:]
                d.ctrl[:] = np.clip(torque, -ctrl.effort, ctrl.effort)
                mj.mj_step(m, d)
                if (
                    d.qpos[2] < 0.43
                    or d.qpos[4] ** 2 + d.qpos[5] ** 2 > 0.141
                    or (d.ncon and obstacles[d.contact.geom].any())
                ):
                    return 2.0 + (len(candidate.loads) - j) * 0.001
            recent.append(np.linalg.norm(d.qpos[:2] - goal))
            if len(recent) > 12:
                closest = min(closest, max(recent[-12:]))
                if closest < 0.339:
                    return closest
        return closest

    best = evaluate(g)
    if best < 0.358:
        return
    field = Field(tracker.boxes)

    improved = None
    for trial in straighten(g, tick, goal, field):
        score = evaluate(trial)
        if score < min(best, 0.386):
            best, improved = score, trial
            if score < 0.35:
                break
    if improved is not None:
        g.__dict__.update(improved.__dict__)
        g.review = len(g.loads)


def elbows(u, g, tick):
    """Lift the forearms clear of low furniture when backing into a gap."""
    if not getattr(g, "high_elbows", False):
        return u
    u = u.copy()
    w = smooth((tick - (len(g.loads) - 197)) / 57.0)
    for k, sign in [(15, 1), (22, -1)]:
        u[k : k + 4] += w * ([-1.05, 0.12 * sign, 0, -0.65] - u[k : k + 4])
    return u


def straighten(g, tick, goal, field):
    t = np.arange(len(g.loads))
    foot = g.feet[0]
    last = np.where(g.moving.any(1))[0][-1] + 1
    k = tick
    yaw = g.posture[0][k, 2]
    origin = foot[k, :, :2].mean(0)
    angles = np.linspace(-np.pi, np.pi, 128, endpoint=False)
    pts = goal + 0.388 * direction(angles)
    gaps = field.query(pts)[0][:, field.solid].min(1)
    dest = pts[np.argmax(gaps - 0.025 * np.linalg.norm(pts - origin, axis=1))]
    angle = np.arctan2(*(dest - origin)[::-1])
    phi = yaw + (angle - yaw + np.pi) % (2 * np.pi) - np.pi
    ends, legs = np.where((~g.moving[1:]) & g.moving[:-1])
    pivots = [(i + 1, j) for i, j in zip(ends, legs) if i >= k]
    if len(pivots) < 3 or np.linalg.norm(origin - dest) > 1.65:
        return
    # Direct side steps, then curved approaches that face away from the wall.
    side = np.sign((origin - goal) @ direction(phi + np.pi / 2)) or 1
    for offset, delta, pitch, twist, width in [
        (-0.068, 0.0, 0.03, 1, 0.0),
        (-0.092, 0.0, 0.04, 1, 0.0),
        (-0.064, 0.36, 0.04, 1, 0.0),
        (-0.064, -0.34, 0.04, 1, 0.0),
        (-0.028, 0.0, -0.18, 0.14, 0.0),
        (-0.075, 0.0, -0.18, 0.14, 0.0),
        (0.04, 0.0, 0.03, 1, 0.0),
        (0.04, 0.24, 0.03, 1, 0.0),
        (0.04, -0.26, 0.03, 1, 0.0),
        (0.026, 0.96, 0.0, 0.22, 0.21),
        (0.045, 0.96, 0.0, 0.22, 0.21),
        (0.026, 0.96, -0.13, 0.22, 0.21),
        (0.045, 0.75, 0.0, 0.0, 0.21),
        (0.04, 0.68, -0.04, 0.0, 0.16),
        (0.025, 0.43, 0.04, 0.43, 0.12),
    ]:
        delta *= side
        width *= side
        h = deepcopy(g)
        h.high_elbows = bool(width)
        target = dest + offset * (dest - goal) / 0.388
        shift = np.zeros_like(foot[:, :, :2])
        for num, (stop, j) in enumerate(pivots):
            b = np.where(~g.moving[: stop - 1, j])[0][-1]
            u = min(1.0, (num + 1) / max(1, len(pivots) - 1))
            w = smooth((t - b) / (stop - b))
            theta = yaw + smooth(u * 1.9) * (phi + delta - yaw)
            pos = (
                origin
                + u * (target - origin)
                + 9.2 * u * u * u * (1 - u) * width * direction(phi + np.pi / 2)
                + (-1) ** j * (0.053 if width else 0.064) * direction(theta + np.pi / 2)
            )
            shift[:, j] += w[:, None] * (pos - foot[stop, j, :2] - shift[-1, j])
            h.feet[0][:, j, 3] += w * (theta - h.feet[0][stop, j, 3])
        adjust(h, shift)
        w = smooth((t - k) / (last - k) * 1.9)
        pose = h.posture[0]
        pose[:, [0, 1, 2, 3]] += w[:, None] * (
            [0.695, pitch, phi + delta, 0.86 * pitch] - pose[:, [0, 1, 2, 3]]
        )
        h.posture = reference(pose)
        a = getattr(g, "twist", np.zeros(len(t)))
        h.twist = a + w * (twist - a)
        yield h


def release_lean(g, boxes):
    """Unload a forward lean between beams once the stance is clear."""
    if not boxes or not hasattr(g, "feet"):
        return
    pose = g.posture[0]
    field = Field(boxes)
    overhead = (field.bottom > 0.66) & (field.bottom < 1.25)
    if overhead.any() and np.min(pose[:, 0]) > 0.55:
        xy = g.feet[0][:, :, :2].mean(1)
        dist = field.query(xy)[0][:, overhead].min(1)
        w = (
            smooth((dist - 0.31) / 0.4)
            * smooth((np.arange(len(pose)) - 111) / 66)
            * smooth((pose[:, 1] - 0.175) / 0.25)
        )
        # Avoid a short rise and dip between closely spaced lintels.
        w = grey_opening(w, size=42)
        pose[:, [0, 1, 3]] += w[:, None] * ([0.691, 0.189, 0.153] - pose[:, [0, 1, 3]])
        g.posture = reference(pose)
