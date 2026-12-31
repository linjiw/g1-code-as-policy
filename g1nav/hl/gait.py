"""Footfall schedule and backward divergent component preview, at arena control rate."""

import math

import numpy as np

DT = 0.02


def smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u**3 * (10 + u * (-15 + 6 * u))


def direction(yaw):
    return np.array([np.cos(yaw), np.sin(yaw)]).T


def reference(x):
    v = np.diff(x, axis=0, append=x[-1:]) / DT
    a = np.diff(v, axis=0, prepend=v[:1]) / DT
    return x, v - 0.5 * DT * a, a


class Gait:
    """Time-indexed references for feet, pelvis, waist and support.

    Each step supplies one sole pose (x,y,z,yaw), total ticks, double-support
    ticks and swing clearance. Foot zero is the left. Load is its share of the
    ground force. The other foot supports the full weight while it swings.
    """

    compact = False

    def __init__(self, xy, yaw, steps, height=0.705, pitch=0.03, waist=0.05):
        start = 55
        total = start + sum(s[1] for s in steps) + 100
        t = np.arange(total)
        feet = np.zeros((total, 2, 4))
        load = np.full(total, 0.5)
        moving = np.zeros((total, 2), bool)
        for j in range(2):
            feet[:, j, :2] = xy + 0.034 * direction(yaw) + (-1) ** j * 0.1185 * direction(yaw + math.pi / 2)
            feet[:, j, 3] = yaw
        k = start
        prev, old_ds = 0.0, 6
        floor = np.zeros(total)
        for i, (target, dur, ds, lift) in enumerate(steps):
            j = i % 2
            load[k - old_ds : k] = load[k - old_ds - 1] + (j - load[k - old_ds - 1]) * smooth(
                (np.arange(old_ds) + 0.5) / old_ds
            )
            load[k : k + dur] = j
            u = np.arange(dur - ds) / (dur - ds)
            f = feet[k, j].copy()
            h = target[2]
            if h != f[2]:
                # Clear the riser vertically first on the way up, horizontally first on descent.
                up = h > f[2]
                delay, rise = (0.26, 0.57) if prev > 0 else (0.08, 0.72)
                slide = smooth((u - delay) / (1 - delay)) if up else smooth(u / (1 - delay))
                raise_foot = smooth(u / rise) if up else smooth((u - (1 - rise)) / rise)
                seg = f + (target - f) * slide[:, None]
                seg[:, 2] = f[2] + (h - f[2]) * raise_foot
                lift = 0.035
            else:
                seg = f + (target - f) * smooth(u)[:, None]
            seg[:, 2] += lift * (4 * u * (1 - u)) ** 2
            if h != prev:
                midpoint = k + dur - 0.5 * ds + 12 * np.sign(h - prev)
                floor += (h - prev) * smooth(0.5 + (t - midpoint) / (22 + ds))
            old_ds, prev = ds, h
            feet[k : k + len(u), j] = seg
            feet[k + len(u) :, j] = target
            moving[k : k + len(u), j] = True
            k += dur
        load[k - old_ds : k] = load[k - old_ds - 1] + (0.5 - load[k - old_ds - 1]) * smooth(
            (np.arange(old_ds) + 0.5) / old_ds
        )
        loads = np.stack([load, 1 - load], axis=1)
        zmp = (feet[:, :, :3] * loads[:, :, None]).sum(axis=1)
        ramp = smooth((t - 9) / 38)
        posture = np.column_stack(
            [0.75 + (height - 0.75) * ramp, pitch * ramp, feet[:, :, 3].mean(axis=1), waist * ramp]
        )
        self.omega = np.sqrt(9.81 / (posture[:, 0] - 0.065))
        posture[:, 0] += floor
        # Solve the divergent component of motion (DCM) backwards with a
        # constant terminal center of pressure, assuming a linear inverted pendulum.
        self.dcm = zmp[:, :2].copy()
        decay = np.exp(-DT * self.omega)
        for i in range(total - 2, -1, -1):
            self.dcm[i] += decay[i] * (self.dcm[i + 1] - self.dcm[i])
        self.feet = reference(feet)
        self.posture = reference(posture)
        self.loads = loads
        self.moving = moving
        self.zmp = zmp
