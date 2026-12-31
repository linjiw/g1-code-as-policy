"""A fixed-latency Arena stack with range feedback at takeoff and pitch feedback in flight."""

import mujoco as mj
import numpy as np

from g1nav.hl import stack as base
from g1nav.hl.controller import Controller

from .jumps import LONG
from .schedule import Sequence, align, land
from .sensors import Rig


class Balance(Controller):
    def flight(self, q, pulse, j):
        # Adjust where both heels land. Too much forward rotation needs
        # more hip flexion. Sample pitch near the apex and on the way down.
        start, end, nominal, bias = (15, 30, 0.43, 0.045) if pulse is LONG else (12, 23, 0.474, 0.0)
        if j < start or j >= end:
            return pulse[j]
        w, x, y, z = q[3:7]
        pitch = np.arcsin(2 * (w * y - z * x))
        if j == start:
            self.trim = np.clip(bias + 3.7 * (nominal - pitch), -0.098, 0.103)
        if pulse is LONG and j == 23:
            self.trim -= np.clip(2.25 * (pitch + 0.58 * self.trim - 0.628), -0.035, 0.115)
        u = pulse[j].copy()
        u[[0, 6]] += self.trim
        return u

    def control(self, q, v, gait, tick):
        if isinstance(gait, Sequence):
            offset, part = next(pair for pair in reversed(gait.parts) if pair[0] <= tick)
            tick -= offset
            if isinstance(part, np.ndarray):
                return self.flight(q, part, tick)
            if tick == 0 and offset > 0:
                self.d.qpos[:] = q
                mj.mj_kinematics(self.m, self.d)
                r = self.d.xmat[self.foot_ids].reshape(2, 3, 3)
                feet = self.d.xpos[self.foot_ids] + 0.035 * (r[:, :, 0] - r[:, :, 2])
                land(part, feet[:, :2])
            gait = part
        return super().control(q, v, gait, tick)


class Tracker(base.Tracker):
    def __init__(self, model, comp, mode, scan_source):
        super().__init__(model, comp)
        self.ctrl = Balance(model, self.ctrl.kp, self.ctrl.kd)
        self.rig = Rig(model, mode)
        self.source = scan_source

    def reset(self, q):
        super().reset(q)
        self.scans = []
        self.scan = None
        self.rig.frames = 0

    def step(self, packet, q, v):
        plan, tick, _odom = packet
        if self.tick % 15 == 0:
            self.scan = self.rig.observe(q) if self.source is None else self.source(self.tick)
            if isinstance(plan, Sequence):
                points = self.scan.world()
                for due, g, strip in plan.strips:
                    if tick <= due and due - tick < 180:
                        strip.add(points)
        if isinstance(plan, Sequence):
            for due, g, strip in plan.strips:
                if tick == due:
                    center = g.feet[0][-1, :, :2].mean(axis=0)
                    correction = strip.correction(center)
                    if correction is not None:
                        align(g, correction * strip.heading)
                    self.scans.append(
                        {
                            "returns": strip.hits,
                            "shift": correction,
                            "height": strip.height,
                            "width": strip.far - strip.near if strip.hits else None,
                        }
                    )
        return super().step(packet, q, v)
