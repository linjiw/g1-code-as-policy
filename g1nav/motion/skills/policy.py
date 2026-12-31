"""Implicit-damping controller with a separate flat-ground predictor."""

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from g1nav.hl.gait import direction, reference, smooth
from g1nav.hl_clean.schedule import Sequence, adjust, land, schedule
from g1nav.hl_clean.stack import Balance as Base
from g1nav.hl_rooms.route import Field
from g1nav.hl_rooms.route import gait as room_gait
from g1nav.loop import _yaw
from g1nav.route import PLAY_ROUTE, CostRoute

from ..geometry import prediction_model
from . import parameters
from .brake import brake

BRAKE = brake(parameters("brake"))

BRAKE[:, [16, 23]] += np.interp(np.arange(34), [0, 4, 13, 22, 32], [-0.25, -0.14, -0.13, -0.055, 0])[
    :, None
] * [1, -1]
BRAKE[:, [17, 24]] += np.interp(np.arange(34), [0, 5, 17, 26, 32], [-0.19, -0.17, -0.11, -0.03, 0])[
    :, None
] * [1, -1]


class Balance(Base):
    def flight(self, q, pulse, j):
        return self.impulse[j]

    def control(self, q, v, gait, tick):
        if isinstance(gait, Sequence):
            ramp = smooth((tick - 98) / 75)
            self.tucked[3:7] = np.array([-0.12, 0.01, -0.21, -0.65]) + ramp * np.array(
                [-0.40, 0.10, 0.09, -0.16]
            )
            self.tucked[10:14] = self.tucked[3:7] * [1, -1, -1, 1]
            from g1nav.motion.skills.preview import tune

            for due, (start, theta) in gait.launch.items():
                if tick == due:
                    u = next(p for i, p in gait.parts if i == due)
                    self.impulse = tune(self.m, q, v, u, start, theta, 0).copy()
                elif tick in (due + 12, due + 22):
                    j = tick - due
                    self.impulse[j:] = tune(self.m, q, v, self.impulse, start, theta, j)

        if getattr(gait, "compact", False):
            w = gait.twist[min(tick, len(gait.twist) - 1)] if hasattr(gait, "twist") else 0.0
            self.tucked[0] = w * 1.54
            fold = w + 0.68 * w * (1 - w)
            self.tucked[3:7] = (1 - fold) * np.array([-0.12, 0.01, -0.21, -0.65]) + fold * np.array(
                [0, 0.09, 0, 1.57]
            )
            self.tucked[10:14] = self.tucked[3:7] * [1, -1, -1, 1]
        return super().control(q, v, gait, tick)


class Fallback:
    def __init__(self, start, goal, boxes):
        self.start = start
        self.goal = goal
        self.boxes = boxes

    @property
    def path(self):
        return CostRoute(self.start, self.goal, self.boxes, **PLAY_ROUTE).path


def make_gait(start, goal, boxes, yaw):
    low = [b for b in boxes if b["z_top"] < 0.25]
    strips = [b for b in low if max(b["half_xy"]) > 0.4]
    if strips and not any(0.25 < b["z_top"] < 1.4 for b in boxes):
        from g1nav.motion.skills.terrain import across

        return across(start, goal, boxes, yaw, strips)
    if low and not any(0.25 < b["z_top"] < 1.4 for b in boxes):
        from g1nav.motion.skills.rubble import traverse

        return traverse(start, goal, boxes, yaw, low, adaptive=False)
    if not any(b["z_bottom"] < 0.65 for b in boxes):
        return schedule(CostRoute(start, goal, boxes, **PLAY_ROUTE), yaw, boxes)
    g = room_gait(start, goal, boxes, yaw, Fallback(start, goal, boxes))
    # A crouching pelvis typically trails the support point. Keep the
    # final support polygon inside the goal disk, including this offset.
    root = g.posture[0]
    soles = g.feet[0][:, :, :2].mean(1)
    t = np.arange(len(root))
    rel = soles[-1] - 0.125 * direction(root[-1, 2]) - goal
    length = np.linalg.norm(rel)
    if length > 0.325:
        shift = rel * (0.304 / length - 1.0)
        adjust(
            g,
            np.broadcast_to(shift, (len(t), 2, 2)) * smooth((t - len(t) + 215) / 103)[:, None, None],
        )
    if root[:, 0].min() < 0.52:
        field = Field(boxes)
        d = field.query(soles)[0]
        near = np.min(np.where((field.bottom > 0.57) & (field.bottom < 0.9), d, 8.0), axis=1)
        lift = gaussian_filter1d(smooth((near - 0.34) / 0.51), 8) * smooth((t - 9) / 42)
        lift *= smooth((0.595 - root[:, 0]) / 0.105)
        root[:, [0, 1, 3]] += lift[:, None] * ([0.612, 0.53, 0.44] - root[:, [0, 1, 3]])
        g.posture = reference(root)
        g.compact = False
    return g


def select_brake(q, boxes):
    # Predict side clearance through the forward swing and the settling stance.
    walls = [b for b in boxes if b["z_top"] > 0.35 and b["z_bottom"] < 1.05]
    if walls:
        f = Field(walls)
        yaw = _yaw(q[3:7])
        forward = direction(yaw)
        left = direction(yaw + np.pi / 2)
        points = q[:2] + np.outer(np.array([0.22, 0.44, 0.63]), forward) + 0.042 * left
        gap, normal = f.query(points)
        rhs = normal @ left
        mask = np.where(abs(rhs) > 0.76, gap, np.inf)
        k = np.unravel_index(mask.argmin(), mask.shape)
        if mask[k] < 0.335:
            return 1 if rhs[k] < 0 else -1
    return 0


class Policy:
    def reset(self, qpos, qvel):
        self.side = select_brake(qpos, self.boxes)
        if self.side:
            # The fitted deceleration ends in a guarded arm pose.
            self.brake = np.array(parameters(f"guard{self.side}"))
            if self.side == 1:
                self.brake[:, 15:19] += np.interp(np.arange(34), [21, 28, 33], [0, 1, 1])[:, None] * [
                    0.38,
                    -0.44,
                    0.09,
                    -0.30,
                ]
        else:
            self.brake = BRAKE
        self.m = prediction_model(self.scene)
        self.ctrl = Balance(self.m, self.c.KP_MJ, self.c.KD_MJ)
        self.pred = mj.MjData(self.m)
        self.pred.qpos[:] = qpos
        self.pred.qvel[:] = qvel
        self.tick = 0
        self.yaw = _yaw(qpos[3:7]) - self.side * 0.17
        self.g = None

    def plan(self, d):
        mj.mj_kinematics(self.m, d)
        feet = self.ctrl.foot_ids
        r = d.xmat[feet].reshape(2, 3, 3)
        soles = d.xpos[feet] + 0.035 * (r[:, :, 0] - r[:, :, 2])
        xy = soles[:, :2].mean(0) - 0.034 * direction(self.yaw)
        self.g = make_gait(xy, self.goal, self.boxes, self.yaw)
        self.align(self.g, soles, d)
        if getattr(self.g, "rubble", False):
            # Predict contacts using the estimated state and known geometry.
            # No rollout has access to future noise or to the benchmark plant.
            from g1nav.motion.skills.rubble import traverse

            m = prediction_model(self.scene, self.boxes)
            low = [b for b in self.boxes if b["z_top"] < 0.25]
            best = self.horizon(m, d, self.g)
            for angle in (-0.11, 0.11, -0.08, 0.08, -0.045, 0.045, 0.0):
                if np.isinf(best):
                    break
                try:
                    g = traverse(xy, self.goal, self.boxes, self.yaw, low, angle, adaptive=True)
                except ValueError:
                    continue
                self.align(g, soles, d)
                safe = self.horizon(m, d, g)
                if safe > best:
                    self.g, best = g, safe

    def horizon(self, m, state, g):
        # Longest predicted contact-free prefix. Run the nominal controller
        # with estimated initial conditions, stopping at the first collision.
        ctrl = Balance(m, self.c.KP_MJ, self.c.KD_MJ)
        d = mj.MjData(m)
        d.qpos[:], d.qvel[:] = state.qpos, state.qvel
        obs = np.array([m.geom(i).name.startswith("obstacle_") for i in range(m.ngeom)])
        for tick in range(len(g.loads) - 1):
            u = ctrl.control(d.qpos, d.qvel, g, tick)
            for _ in range(4):
                d.ctrl[:] = np.clip(self.c.KP_MJ * (u - d.qpos[7:]), -self.c.EFFORT_MJ, self.c.EFFORT_MJ)
                mj.mj_step(m, d)
                if d.qpos[2] < 0.40 or (d.ncon and obs[d.contact.geom].any()):
                    return tick
        return np.inf

    @staticmethod
    def align(gait, soles, d):
        if isinstance(gait, Sequence):
            gait.compact = False
        g = gait.parts[0][1] if isinstance(gait, Sequence) else gait
        land(g, soles[:, :2])
        p = g.posture[0]
        p[:, [0, 1, 3]] += (1 - smooth(np.arange(len(p)) / 38))[:, None] * (
            [d.qpos[2], np.arcsin(-d.xmat[1, 6]), d.qpos[21]] - p[0, [0, 1, 3]]
        )
        g.posture = reference(p)

    def act(self, feed, qpos, qvel, obs_noise):
        d, C = self.pred, self.c
        # Use base odometry and fuse the noisy IMU / encoders with a one-tick prediction.
        n = np.zeros(64) if obs_noise is None else obs_noise
        trust = (
            0.42
            if isinstance(self.g, Sequence)
            and any(-30 <= self.tick - len(BRAKE) - j <= 24 for j in self.g.launch)
            else 1.0
        )
        odom = qpos[:7].astype(np.float32).astype(float)
        d.qvel[:3] += 0.9 * (odom[:3] - d.qpos[:3]) / 0.02
        d.qpos[:7] = odom
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, d.qpos[3:7])
        mj.mju_quatIntegrate(d.qpos[3:7], np.cross(n[61:64], -mat[6:]), 0.035 * trust)
        d.qpos[7:] += 0.10 * trust * (qpos[7:] + n[:29] - d.qpos[7:])
        d.qvel[6:] += 0.06 * trust * (qvel[6:] + n[29:58] - d.qvel[6:])
        d.qvel[3:6] += 0.08 * trust * (qvel[3:6] + n[58:61] - d.qvel[3:6])
        if self.tick < len(BRAKE):
            u = self.brake[self.tick]
        else:
            if self.g is None:
                self.plan(d)
            u = self.ctrl.control(d.qpos, d.qvel, self.g, self.tick - len(BRAKE))
        for _ in range(4):
            d.ctrl[:] = np.clip(C.KP_MJ * (u - d.qpos[7:]), -C.EFFORT_MJ, C.EFFORT_MJ)
            mj.mj_step(self.m, d)
        self.tick += 1
        return u
