"""Dynamics prediction and 50 Hz feedback."""

import mujoco as mj
import numpy as np

from g1nav.loop import _yaw
from g1nav.plant import build_model, load_component
from g1nav.tracker import ProprioNoise

from .controller import Controller
from .gait import DT, Gait


class Tracker:
    def __init__(self, m, comp):
        self.ctrl = Controller(m, np.array(comp["pd"]["kp"]), np.array(comp["pd"]["kd"]))
        self.limits = np.array(comp["pd"]["effort_limit"])
        self.pred = mj.MjData(m)
        self.substeps = comp["decimation"]

    def reset(self, q):
        mj.mj_resetData(self.ctrl.m, self.pred)
        self.pred.qpos[:] = q
        self.wait = Gait(q[:2], _yaw(q[3:7]), [], height=0.75, pitch=0, waist=0)
        self.stand = q[7:].copy()
        self.tick = 0

    def set_noise(self, seed, key, scale=1.0):
        self.noise = ProprioNoise(seed, key, scale)

    def step(self, packet, q, v):
        gait, elapsed, odom = packet
        # Correct the predicted base velocity with position drift since the last tick.
        # Fuse noisy gyroscope and encoder samples with a one-tick dynamics prediction.
        n = self.noise.draw()
        d = self.pred
        linear, gravity, angle, rate, gyro = getattr(self, "gains", (0.9, 0.035, 0.10, 0.06, 0.08))
        d.qvel[:3] += linear * (odom[:3] - d.qpos[:3]) / DT
        d.qpos[:7] = odom
        orientation = d.qpos[3:7]
        # Fuse orientation from arena odometry with noisy projected gravity.
        r = np.empty(9)
        mj.mju_quat2Mat(r, q[3:7])
        measured = -r[6:] + n[61:64]
        mj.mju_quat2Mat(r, orientation)
        mj.mju_quatIntegrate(orientation, np.cross(measured, -r[6:]), gravity)
        d.qpos[7:] += angle * (q[7:] + n[:29] - d.qpos[7:])
        d.qvel[6:] += rate * (v[6:] + n[29:58] - d.qvel[6:])
        d.qvel[3:6] += gyro * (v[3:6] + n[58:61] - d.qvel[3:6])
        if self.tick < 6:
            u = self.stand
        else:
            u = self.ctrl.control(d.qpos, d.qvel, gait if gait is not None else self.wait, elapsed)
        for _ in range(self.substeps):
            tau = self.ctrl.kp * (u - d.qpos[7:]) - self.ctrl.kd * d.qvel[6:]
            d.ctrl[:] = np.clip(tau, -self.limits, self.limits)
            mj.mj_step(self.ctrl.m, d)
        self.tick += 1
        return u


class Stack:
    """A controller model with its own state, separate from the simulator."""

    feed_limits = None

    def __init__(self, boxes):
        from g1nav.robot import robot_dir

        self.robot_dir = robot_dir()
        self.comp = load_component()
        self.model = build_model(self.comp, self.robot_dir, boxes)
