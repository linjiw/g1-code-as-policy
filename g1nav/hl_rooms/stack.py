"""Pure joint-target controller for Arena's standing and in-motion panels."""

import mujoco as mj
import numpy as np

from g1nav.hl.gait import direction, reference, smooth
from g1nav.hl_clean import stack as clean
from g1nav.hl_clean.schedule import land
from g1nav.loop import _yaw, stand_plan
from g1nav.route import PLAY_ROUTE, CostRoute

from .brake import BRAKE
from .route import gait


def moving(q):
    return q[10] - q[16] > 0.65


def walk(start, goal, boxes, yaw):
    route = CostRoute(start, goal, boxes, **PLAY_ROUTE)
    return gait(start, goal, boxes, yaw, route)


class Planner:
    history = 4

    def __init__(self, model, feet):
        self.model = model
        self.data = mj.MjData(model)
        self.feet = feet

    def reset(self, seed, delay):
        self.last = None

    def sole_origin(self, q, yaw):
        d = self.data
        d.qpos[:] = q
        mj.mj_kinematics(self.model, d)
        r = d.xmat[self.feet].reshape(2, 3, 3)
        soles = d.xpos[self.feet] + 0.035 * (r[:, :, 0] - r[:, :, 2])
        self.soles = soles[:, :2].copy()
        return soles[:, :2].mean(0) - 0.034 * direction(yaw)

    def plan(self, history, boxes, route, prev=None):
        q = history[-1]
        yaw = _yaw(q[3:7])
        start = q[:2].astype(float)
        if self.last is not None:
            start = self.sole_origin(q, yaw)
        elif moving(q):
            start += 0.428 * direction(yaw) + 0.051 * direction(yaw + np.pi / 2)
        plan = stand_plan(q)
        g = walk(start, route.goal, boxes, yaw)
        if self.last is not None:
            land(g, self.soles)
            # Between goals the plant stays live. Blend from measured crouch and twist.
            p = g.posture[0]
            blend = 1 - smooth((np.arange(len(p)) - 7) / 40)
            p[:, [0, 1, 3]] += blend[:, None] * (
                np.array([q[2], np.arcsin(-self.data.xmat[1, 6]), q[21]]) - p[0, [0, 1, 3]]
            )
            g.posture = reference(p)
            if not hasattr(g, "twist"):
                g.twist = np.zeros(len(p))
            g.twist += blend * (q[19] / 1.54 - g.twist[0])
        elif moving(q):
            p = g.posture[0]
            p[:, 0] -= 0.051 * (1 - smooth(np.arange(len(p)) / 35))
            p[:, 3] -= 0.37 * (1 - smooth(np.arange(len(p)) / 35))
            g.posture = reference(p)
        self.last = g
        plan["gait"] = g
        plan["rule"] = "rooms"
        return plan


class Balance(clean.Balance):
    def sense(self, scan):
        # Local side clearance from the latest depth image and/or laser scan.
        # Limit the contribution to the upper body. A virtual plane, outlier or
        # missing scan must not displace a load-bearing foot.
        cloud = scan.world()
        x, y, _ = ((cloud - scan.origin) @ scan.rotation).T
        band = (x > -0.24) & (x < 0.54) & (cloud[:, 2] > 0.48) & (cloud[:, 2] < 1.32)
        for j, side in enumerate((y, -y)):
            near = side[band & (side > 0.10)]
            gap = np.partition(near, 2)[2] if len(near) > 2 else np.inf
            self.near[j] = np.clip((0.48 - gap) / 0.22, 0, 1)

    def control(self, q, v, gait, tick):
        if gait is BRAKE:
            return BRAKE[tick]
        if gait.compact:
            w = gait.twist[min(tick, len(gait.twist) - 1)] if hasattr(gait, "twist") else 0.0
            self.tucked[0] = w * 1.54
            self.tucked[3:7] = np.array([-0.12, 0.01, -0.21, -0.65]) + w * np.array([0.12, 0.08, 0.21, 2.22])
            self.tucked[10:14] = self.tucked[3:7] * [1, -1, -1, 1]
            self.arms += 0.12 * (self.near - self.arms)
            self.tucked[5] -= 0.086 * (1 - w) * self.arms[0]
            self.tucked[12] += 0.086 * (1 - w) * self.arms[1]
            self.guarded += int(max(self.arms) > 0.2 and w < 0.8)
        return super().control(q, v, gait, tick)


class Tracker(clean.Tracker):
    def reset(self, q):
        super().reset(q)
        self.ctrl.near = np.zeros(2)
        self.ctrl.arms = np.zeros(2)
        self.ctrl.guarded = 0
        self.braking = moving(q)
        self.current = None

    def step(self, packet, q, v):
        if self.tick % 15 == 1:
            self.ctrl.sense(self.scan)
        gait, elapsed, odom = packet
        # Keep balancing at the terminal footsteps when the Arena switches to hold.
        if gait is not None and self.current is not gait:
            self.current = gait
            self.epoch = max(len(BRAKE) if self.braking else 0, self.tick - elapsed)
        if self.current is not None:
            packet = self.current, self.tick - self.epoch, odom
        if self.braking:
            if self.tick == 0:
                self.pred.qvel[:] = v
            if self.tick < len(BRAKE):
                self.stand = BRAKE[self.tick]
                packet = BRAKE, self.tick, odom

        return super().step(packet, q, v)
