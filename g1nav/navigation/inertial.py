"""Short-horizon implicit-damping state observer for steering and takeoff."""

import mujoco as mj
import numpy as np


def correct(state, odometry, gain):
    # Use the base pose innovation. Retain the joint prediction over
    # high-acceleration transients, then resume normal sensor fusion.
    state.qvel[:3] += gain * (odometry[:3] - state.qpos[:3]) / 0.02
    state.qpos[:7] = odometry


def predict(tracker, targets, effort):
    model, state, kp = tracker.ctrl.m, tracker.pred, tracker.ctrl.kp
    for _ in range(4):
        state.ctrl[:] = np.clip(kp * (targets - state.qpos[7:]), -effort, effort)
        mj.mj_step(model, state)
    tracker.tick += 1
    return targets
