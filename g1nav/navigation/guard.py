"""Protect the loaded side of the body during the first support transfers."""

from types import SimpleNamespace

import numpy as np

from g1nav.hl.gait import direction, smooth
from g1nav.hl_nav.policy import Balance
from g1nav.hl_rooms.brake import BRAKE
from g1nav.hl_rooms.route import Field
from g1nav.loop import _yaw

from .clearance import watch
from .finish import approach, elbows
from .library import control, recovery
from .run import check_turn, sprint_feedback
from .stones import traverse


def wall(q, boxes):
    walls = [b for b in boxes if b["z_top"] > 0.48 and b["z_bottom"] < 1.05]
    if not walls:
        return 0
    yaw = _yaw(q[3:7])
    left = direction(yaw + np.pi / 2)
    front = q[:2] + np.outer(np.linspace(0.19, 0.64, 10), direction(yaw)) + 0.042 * left
    gap, normal = Field(walls).query(front)
    side = normal @ left
    dist = np.where(abs(side) > 0.63, gap, np.inf)
    idx = np.unravel_index(dist.argmin(), dist.shape)
    return -np.sign(side[idx]) * smooth((0.315 - dist[idx]) / 0.072)


class Tuck:
    guard = 0

    def control(self, q, v, gait, tick):
        u = super().control(q, v, gait, tick)
        if self.guard and gait is not BRAKE and tick < 125:
            sign = np.sign(self.guard)
            i = 15 if sign > 0 else 22
            # Taper the shoulder guard as the second foot moves off the wall.
            w = abs(self.guard) * (1 - smooth((tick - 55) / 70))
            aim = np.array([-0.38, -0.185 * sign, -0.34 * sign, -0.86])
            u = u.copy()
            u[i : i + 4] += w * (aim - u[i : i + 4])
        return u


class Protected(Tuck, Balance):
    def control(self, q, v, gait, tick):
        if tick == 0 and self.guard and gait is not BRAKE and hasattr(self, "effort"):
            state = SimpleNamespace(qpos=q, qvel=v)
            protect_entry(self.m, self, state, gait, implicit=self.m.dof_damping[6] > 0)
        return elbows(super().control(q, v, gait, tick), gait, tick)


class LandingBalance(Tuck, recovery.Balance):
    pass


class WebTracker(control.Tracker):
    def reset(self, q):
        super().reset(q)
        self.ctrl.guard = wall(q, self.boxes) if self.braking else 0
        self.slip = 0.0

    def step(self, packet, q, v):
        g = packet[0]
        if getattr(self, "running", False) or getattr(self.planner.last, "stepping_tour", False):
            residual = np.linalg.norm(packet[2][:3] - self.pred.qpos[:3])
            self.slip, self.gains = sprint_feedback(residual, self.slip)
        if hasattr(self.planner.last, "release") and self.tick == self.planner.last.release:
            if hasattr(g, "bend"):
                check_turn(self, g)
            self.epoch = self.tick
            self.braking = False
        if g is not None:
            if getattr(g, "rubble", False) and self.tick == (len(BRAKE) if self.braking else 10):
                candidate = traverse(
                    self,
                    self.ctrl.m,
                    self.pred,
                    self.planner.destination,
                    g.posture[0][0, 2],
                    self.planner.deadline,
                    g,
                )
                if candidate is not None:
                    g.__dict__.clear()
                    g.__dict__.update(candidate.__dict__)
                    self.reviewed = g
                    g.in_transit = True
            if (
                self.current is g
                and getattr(g, "in_transit", False)
                and self.tick - self.epoch >= len(g.loads) - 2
            ):
                g.in_transit = False
            if self.current is g:
                approach(self, g, self.tick - self.epoch, implicit=False)
                watch(self.ctrl.m, self.ctrl, self.pred, g, self.tick - self.epoch)
            if (
                self.planner.motion == "guard"
                and (self.planner.continuing or len(self.boxes) > 20)
                and not getattr(g, "rubble", False)
            ):
                self.reviewed = g
        return super().step(packet, q, v)


def protect_entry(model, ctrl, state, gait, *, implicit=True):
    """Reject an arm or leg path that intersects the wall just after braking."""
    from copy import deepcopy

    import mujoco as mj

    from g1nav.hl_clean.schedule import adjust
    from g1nav.hl_nav.policy import first_walk

    if not ctrl.guard:
        return
    walls = np.array([model.geom(i).name.startswith("obstacle_") for i in range(model.ngeom)])
    d = mj.MjData(model)
    horizon = 225 if isinstance(ctrl, Protected) else 95
    kp, kd, limit = ctrl.kp, ctrl.kd, ctrl.effort

    def ghost_control(weight):
        ghost = type(ctrl)(model, kp, kd)
        ghost.guard = weight
        if isinstance(ghost, Protected):
            ghost.arms, ghost.near, ghost.guarded = ctrl.arms.copy(), ctrl.near.copy(), 0
        return ghost

    def length(g, weight):
        ghost = ghost_control(weight)
        mj.mj_resetData(model, d)
        d.qpos[:], d.qvel[:] = state.qpos, state.qvel
        for i in range(horizon):
            u = ghost.control(d.qpos, d.qvel, g, i)
            for _ in range(4):
                tau = kp * (u - d.qpos[7:])
                if not implicit:
                    tau -= kd * d.qvel[6:]
                d.ctrl[:] = np.clip(tau, -limit, limit)
                mj.mj_step(model, d)
                if d.qpos[2] < 0.46 or (d.ncon and walls[d.contact.geom].any()):
                    return i
        return horizon

    side = np.sign(ctrl.guard)
    best = -1
    walk = first_walk(gait)
    base = deepcopy(walk)
    away = -side * direction(walk.posture[0][0, 2] + np.pi / 2)
    trials = [(0, 0), (0, 0.65), (0, 1), (0.085, 0.55), (0.105, 0.95), (0.13, 0), (0.07, 0.32)]
    if isinstance(ctrl, Protected):
        trials = [
            (0, abs(ctrl.guard)),
            (0, 0),
            (0, 0.45),
            (0.095, 0.45),
            (0.11, 0.92),
            (0.085, 0),
            (0.14, 0.8),
            (0.122, 1.22),
            (0.082, 1.43),
            (0.092, 1.67),
            (0.135, 1.48),
            (0.065, 1.16),
            (0.12, 0.62),
            (0.162, 0.9),
        ]
    trials = [(shift, amount, False) for shift, amount in trials]
    if hasattr(base, "twist") and base.twist[:100].max() > 0.2:
        # The wrist can sweep into the wall while twisting to go side-on.
        # Delay the twist until the pelvis is clear of the initial wall.
        trials[1:1] = [
            (0.105, 0.9, True),
            (0.11, 0.35, True),
            (0, 1, True),
            (0, 0.45, True),
            (0, 0, True),
            (0.14, 1.25, True),
        ]
    for shift, amount, delay in trials:
        trial = deepcopy(base)
        if delay:
            trial.twist *= smooth((np.arange(len(trial.twist)) - 231) / 66)
        if shift:
            swings = trial.moving.cumsum(0)
            w = smooth(swings / 14) * (
                1 - smooth((swings - (57 if getattr(base, "rubble", False) else 20)) / 32)
            )
            adjust(trial, w[:, :, None] * away * shift)
        old = walk.__dict__
        walk.__dict__ = trial.__dict__
        result = length(gait, amount * side)
        if result > best:
            best = result
            ctrl.guard = amount * side
            if best == horizon:
                break
        else:
            walk.__dict__ = old
    return best
