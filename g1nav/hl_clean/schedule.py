"""Connect walking and flight segments and update the pressure preview at run time."""

import numpy as np

from g1nav.hl.gait import DT, Gait, direction, reference, smooth
from g1nav.hl.path import (
    arc_length,
    choose_style,
    curve,
    footsteps,
    plan_gait,
    projected,
    stairs,
    terrain_path,
)

from .jumps import LONG, LOW
from .sensors import Strip


class Sequence:
    """Time offsets of walking gaits and joint pulses on the same control clock.

    Navigation uses len(plan.loads) to schedule the next global plan. The
    individual walking gaits own their own time-varying load fractions.
    """

    def __init__(self):
        self.parts = []
        self.loads = range(0)
        self.strips = []

    def add(self, gait, duration):
        self.parts.append((len(self.loads), gait))
        self.loads = range(len(self.loads) + duration)


def align(gait, offset):
    # Move each foot only on its last swing. Propagate the shift backwards
    # through the pressure preview so that balance anticipates the new landing.
    shift = np.zeros((len(gait.loads), 2, 2))
    for j in range(2):
        swing = np.flatnonzero(gait.moving[:, j])[-15:]
        shift[swing, j, :] = smooth(np.arange(15) / 15)[:, None] * offset
        shift[swing[-1] + 1 :, j, :] = offset
    adjust(gait, shift)


def land(gait, feet):
    # Re-anchor on the soles measured at touchdown. Merge back into
    # the nominal footsteps on the first swing of each leg.
    shift = np.zeros((len(gait.loads), 2, 2))
    for j in range(2):
        swing = np.flatnonzero(gait.moving[:, j])
        if len(swing) == 0:
            continue
        i = swing[0]
        k = i + np.argmax(~gait.moving[i:, j])
        shift[:k, j, :] = (1 - smooth((np.arange(k) - i) / (k - i)))[:, None] * (
            feet[j] - gait.feet[0][0, j, :2]
        )
    adjust(gait, shift)


def adjust(gait, shift):
    feet = gait.feet[0]
    feet[:, :, :2] += shift
    gait.feet = reference(feet)
    delta = (shift * gait.loads[:, :, None]).sum(axis=1)
    gait.zmp[:, :2] += delta
    for k in range(len(delta) - 2, -1, -1):
        delta[k] += np.exp(-DT * gait.omega[k]) * (delta[k + 1] - delta[k])
    gait.dcm += delta


def refine(steps, lane, boxes):
    """Recenter each foot in the local gap. The global lane search assumes straight tracks."""
    _, angle, lo, hi, _, _width = lane
    t, n = direction(angle), direction(angle + np.pi / 2)
    obs = np.array(
        [
            (t @ b["center_xy"], n @ b["center_xy"], projected(b, angle), projected(b, angle + np.pi / 2))
            for b in boxes
            if b["z_top"] < 0.2
        ]
    )
    x, y, hx, hy = obs.T
    for pose, *_ in steps:
        w = t @ pose[:2]
        if w < lo or w > hi:
            continue
        u = n @ pose[:2]
        near = np.abs(x - w) - hx
        valid = near < 0.19
        lower = y[valid & (y < u)] + hy[valid & (y < u)]
        upper = y[valid & (y > u)] - hy[valid & (y > u)]
        if len(lower) and len(upper):
            target = 0.5 * (lower.max() + upper.min())
            # Shift inwards when the outer ankle or knee will pass by a close block.
            extra = upper.min() - u < 0.075 and (u - lower.max()) > 0.065
            pose[:2] += n * np.clip(
                (1.0 if extra else 0.50) * (target - u), -0.022 if extra else -0.006, 0.02
            )
    return steps


def schedule(route, yaw, boxes):
    if not any(0 < b["z_top"] <= 0.19 for b in boxes):
        return plan_gait(route, yaw, boxes)
    points, lane, _door = terrain_path(route, boxes)
    rises = sorted(stairs(points, boxes), key=lambda a: a[0])
    if lane and not rises:
        style = choose_style(1.1, None, lane, [])
        steps = footsteps(points, route.start, yaw, style, [], lane)
        return Gait(route.start, yaw, refine(steps, lane, boxes), style.height, style.pitch, style.waist)
    if not rises:
        return plan_gait(route, yaw, boxes)
    arc = arc_length(points)
    seq = Sequence()
    start = route.start
    origin = start
    a = 0.0
    # The final leg goes from the last landing to the goal.
    for seg, rise in enumerate(rises + [None]):
        if rise:
            idx, center, n, half, _h = rise
            normal = n.copy()
            center = center.copy()
            long = half > 0.2
            # Use the approach tangent where the path passes a strip diagonally.
            pre = points[np.argmin(abs(arc - arc[idx] + 0.86))]
            lateral = direction(np.arctan2(n[1], n[0]) + np.pi / 2)
            dy = (center - pre) @ lateral
            dist = half + 0.212
            past = points[np.argmin(abs(arc - arc[idx] - 0.95))]
            theta = np.clip(np.arctan2(dy, (center - pre) @ n), -0.34, 0.34)
            oblique = (half + 0.205 + 0.155 * abs(np.sin(theta))) / np.cos(theta)
            jump = 1.10 if long else 0.767
            if abs(dy) > 0.16 and np.sign(dy) * ((past - center) @ lateral) > 0.25 and 2 * oblique <= jump:
                dist = oblique
                center -= 0.49 * dy * lateral
                n = n * np.cos(theta) + lateral * np.sin(theta)
            stop = center - dist * n
            alpha = np.arctan2(n[1], n[0])
            b = arc[idx] - dist
        else:
            b = arc[-1]
            stop = points[-1]
        keep = (arc > a + 0.035) & (arc < b - 0.035)
        pts = points[keep].copy()
        s = arc[keep]
        if seg:
            pts += (start + np.outer(s - a, direction(yaw)) - pts) * smooth((1.05 - (s - a)) / 0.80)[:, None]
        if rise:
            pts += (stop + np.outer(s - b, n) - pts) * smooth((1.05 - (b - s)) / 0.80)[:, None]
        pts = np.vstack([start, pts, stop])
        path = curve(pts, arc_length(pts), sigma=5)
        style = choose_style(1.1, None, None, True)._replace(ticks=17)
        steps = footsteps(path, start, yaw, style, [], None)
        if not rise:
            # A goal beside rubble can be inside the body's reach while its
            # nominal last foot placement still grazes a block.
            for block in boxes:
                if block["z_top"] > 0.19 or max(block["half_xy"]) > 0.4:
                    continue
                axes = direction(block["yaw"] + np.array([0, np.pi / 2]))
                for foot, *_ in steps:
                    local = axes @ (foot[:2] - block["center_xy"])
                    gap = abs(local) - block["half_xy"]
                    axis = np.argmax(gap)
                    if gap[axis] < 0.136:
                        foot[:2] += axes[axis] * np.sign(local[axis]) * min(0.136 - gap[axis], 0.085)
        if rise:
            for i in [len(steps) - 2, len(steps) - 1]:
                theta = steps[i][0][3]
                angle = theta + (alpha - theta + np.pi) % (2 * np.pi) - np.pi
                steps[i] = (
                    np.r_[stop + (-1) ** i * 0.1185 * direction(angle + np.pi / 2), 0, angle],
                    20,
                    5,
                    0.043,
                )
        g = Gait(origin, yaw, steps, style.height, style.pitch, style.waist)
        pose = g.posture[0]
        ticks = np.arange(len(pose))
        if seg:
            pose[:, [0, 1, 3]] = [0.55, 0.53, 0.42] + smooth((ticks - 7) / 34)[:, None] * np.array(
                [style.height - 0.55, style.pitch - 0.53, style.waist - 0.42]
            )
        if rise:
            # Gait leaves 100 ticks of double support at the end. Crouch,
            # then request a forward DCM shift to build takeoff velocity.
            end = len(pose) - 100
            pose[:, [0, 1, 3]] += smooth((ticks - end + 6) / 28)[:, None] * np.array(
                [0.53 - style.height, 0.60 - style.pitch, 0.42 - style.waist]
            )
            g.dcm[end + 51 :] += 0.45 * n
            seq.strips.append((len(seq.loads) + end - 62, g, Strip(center, normal, n)))
            duration = end + 51 + (15 if long else 14)
        else:
            duration = len(pose)
        g.posture = reference(pose)
        seq.add(g, duration)
        if rise:
            pulse = LONG if long else LOW
            seq.add(pulse, len(pulse))
            start = stop + jump * n
            a = b + jump
            yaw = alpha
            origin = start - 0.034 * n
    return seq
