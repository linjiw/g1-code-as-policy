"""Geometric variants of walking motions for deadlines and low clearances."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from g1nav.hl.gait import Gait, direction, reference, smooth
from g1nav.hl.path import arc_length, curve
from g1nav.hl_clean.schedule import adjust
from g1nav.hl_rooms.route import Field


def quick(start, yaw, goal, boxes):
    line = np.array([start, goal])
    if any(b["z_bottom"] < 0.76 for b in boxes):
        field = Field(boxes)
        raw = field.grid(start, goal)
        if raw is not None and len(raw) > 2:
            raw[0], raw[-1] = start, goal
            line = curve(raw, arc_length(raw), spacing=0.025, sigma=9)
    s = arc_length(line)
    # Spread the initial turn across a few moving steps.
    x = 0.0
    theta = yaw
    steps = []
    while x < s[-1] - 0.001:
        i = len(steps)
        a, b = [np.array([np.interp(max(0.0, x + d), s, u) for u in line.T]) for d in (-0.1, 0.55)]
        turn = (np.arctan2(*(b - a)[::-1]) - theta + np.pi) % (2 * np.pi) - np.pi
        theta += np.clip(turn, -0.29, 0.29)
        advance = min(0.19 + 0.035 * i, 0.274) * np.clip(1.15 - 1.2 * abs(turn), 0.25, 1.0)
        x = min(s[-1], x + advance)
        center = np.array([np.interp(x, s, u) for u in line.T])
        pose = center + (-1) ** i * 0.084 * direction(theta + np.pi / 2)
        steps.append((np.r_[pose, 0, theta], 15, 2, 0.042))
    steps.append(
        (
            np.r_[goal + (-1) ** len(steps) * 0.084 * direction(theta + np.pi / 2), 0, theta],
            16,
            3,
            0.043,
        )
    )
    g = Gait(start, yaw, steps, 0.658, 0.33, 0.3)
    g.compact = True
    return g


def refine(g, boxes, goal, implicit):
    pose = g.posture[0]
    t = np.arange(len(pose))
    feet = g.feet[0][:, :, :2].mean(1)
    # A bent torso puts the pelvis behind the final support point.
    bias = feet[-1] - goal - 0.12 * direction(pose[-1, 2])
    if np.linalg.norm(bias) > 0.34:
        shift = -bias * (1 - 0.31 / np.linalg.norm(bias))
        adjust(g, np.tile(shift, (len(t), 2, 1)) * smooth((t - len(t) + 180) / 65)[:, None, None])
    if np.min(pose[:, 0]) < 0.52:
        field = Field(boxes)
        dist, _ = field.query(feet)
        near = np.min(np.where((field.bottom > 0.57) & (field.bottom < 0.88), dist, 5.0), axis=1)
        # The full crouch has limited range at the hips. Recover height after
        # the beam and stand taller on turns that are clear of the ceiling.
        up = gaussian_filter1d(smooth((near - 0.38) / 0.55), 7)
        up *= smooth((t - 10) / 42)
        base = np.array([0.586, 0.57, 0.43])
        mask = up * smooth((0.59 - pose[:, 0]) / 0.1)
        pose[:, [0, 1, 3]] += mask[:, None] * (base - pose[:, [0, 1, 3]])
        if not implicit:
            pose[:, 1] -= 0.02 * smooth((0.56 - pose[:, 0]) / 0.12)
        g.posture = reference(pose)
    return g


def tour_leg(start, yaw, goal, boxes, route):
    """Preserve direction through turns and keep the turns clear of low desks."""
    blocking = [dict(b, z_bottom=0.0) if b["z_bottom"] < 1.0 else b for b in boxes]
    if not any(b["z_bottom"] < 0.65 for b in blocking):
        return quick(start, yaw, goal, boxes)
    field = Field(blocking)
    points = field.path(start, goal, route)
    dist = field.query(points)[0][:, field.solid].min(1)
    if dist.min() < 0.21:
        return None
    arc = arc_length(points)
    steps = []
    angle = yaw

    def add(point, duration=17):
        sole = point + (-1) ** len(steps) * 0.087 * direction(angle + np.pi / 2)
        steps.append((np.r_[sole, 0.0, angle], duration, 3, 0.041))

    x = 0.0
    while arc[-1] - x > 0.01:
        a, b = [np.array([np.interp(x + s, arc, col) for col in points.T]) for s in (-0.12, 0.43)]
        turn = (np.arctan2(*(b - a)[::-1]) - angle + np.pi) % (2 * np.pi) - np.pi
        while abs(turn) > 0.39:
            angle += 0.245 * np.sign(turn)
            turn -= 0.245 * np.sign(turn)
            add(np.array([np.interp(x, arc, col) for col in points.T]), 16)
        angle += np.clip(turn, -0.275, 0.275)
        ds = min(0.155 + 0.037 * len(steps), 0.232 - 0.16 * abs(turn))
        x = min(arc[-1], x + ds)
        add(np.array([np.interp(x, arc, col) for col in points.T]))
    add(points[-1], 17)
    g = Gait(start, yaw, steps, 0.681, 0.49, 0.46)
    g.compact = True
    return g
