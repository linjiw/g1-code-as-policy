"""World-frame strategies for low obstacles."""

from math import ceil, pi

import numpy as np

from g1nav.hl.gait import Gait, direction, reference, smooth
from g1nav.hl_clean.jumps import pulse
from g1nav.hl_clean.schedule import Sequence

from . import parameters


def jump():
    u = pulse(**parameters("jump"))
    u[:, [16, 23, 17, 24, 18, 25]] = [0.11, -0.11, -0.12, 0.12, -0.81, -0.81]
    return u


def across(start, goal, boxes, yaw, strips):
    axis = strips[0]["yaw"] + (pi / 2 if strips[0]["half_xy"][0] > strips[0]["half_xy"][1] else 0)
    axis += round((yaw - axis) / pi) * pi
    n = direction(axis)
    origin = start
    seq = Sequence()
    seq.launch = {}
    for i, strip in enumerate(sorted(strips, key=lambda b: n @ b["center_xy"]) + [None]):
        end = np.array(strip["center_xy"]) - 0.464 * n if strip else goal
        count = max(4, ceil(np.linalg.norm(end - start) / 0.182))
        count += count % 2
        steps = []
        for k in range(count + 1):
            u = min(1, (k + 1) / count)
            angle = yaw + (axis - yaw) * float(smooth(u * 1.8))
            lateral = direction(angle + pi / 2)
            width = 0.095 + 0.0235 * smooth((u - 0.55) / 0.45)
            pos = start + (end - start) * u + (-1) ** k * width * lateral
            steps.append((np.r_[pos, 0, angle], 19, 5, 0.04))
        g = Gait(origin, yaw, steps, 0.645, 0.53, 0.42)
        z = g.posture[0]
        t = np.arange(len(z))
        if i:
            z[:, [0, 1, 3]] = [0.55, 0.53, 0.42] + smooth((t - 7) / 34)[:, None] * np.array([0.095, 0, 0])
        duration = len(z)
        if strip:
            last = len(z) - 100
            z[:, [0, 1, 3]] += smooth((t - last + 6) / 28)[:, None] * np.array([-0.115, 0.07, 0.0])
            g.dcm[last + 51 :] += 0.45 * n
            duration = last + 66
        g.posture = reference(z)
        g.compact = True
        seq.add(g, duration)
        if strip:
            u = jump()
            seq.launch[len(seq.loads)] = (end, axis)
            seq.add(u, len(u))
            start = end + 1.02 * n
            origin = start - 0.034 * n
            yaw = axis
    return seq
