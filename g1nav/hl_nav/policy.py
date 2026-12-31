"""Whole-body motion selection from measured start and a static obstacle map."""

from pathlib import Path

import mujoco as mj
import numpy as np

from g1nav.hl.gait import direction, reference, smooth
from g1nav.hl_clean.jumps import LOW, pulse
from g1nav.hl_clean.schedule import Sequence, land, schedule
from g1nav.hl_rooms import stack as rooms
from g1nav.hl_rooms.brake import BRAKE
from g1nav.hl_rooms.route import Field
from g1nav.loop import _yaw, stand_plan
from g1nav.route import PLAY_ROUTE, CostRoute

from .footholds import tracks
from .forecast import landing
from .walk import quick, refine, tour_leg


def twin_brake():
    offsets = np.loadtxt(Path(__file__).with_name("brake.txt"))
    t = [0, 4, 8, 12, 16, 20, 25, 31]
    u = BRAKE.copy()
    for j, values in enumerate(offsets.T):
        u[:, j] += np.interp(np.arange(len(u)), t, np.r_[values, 0])
    return u


TWIN_BRAKE = twin_brake()
TWIN_JUMP = pulse([0, 3, 5, 10, 14, 18, 22, 28], np.loadtxt(Path(__file__).with_name("flight.txt")), 31)


def first_walk(g):
    return g.parts[0][1] if isinstance(g, Sequence) else g


def wide_strip(b):
    return min(b["half_xy"]) > 0.205 and max(b["half_xy"]) > 0.4


def blocked_door(start, goal, boxes):
    # A broad low sill may be the only link between two rooms. Keep small
    # low furniture solid and only enable long flight if walking fails.
    if not any(0 < b["z_top"] <= 0.19 and wide_strip(b) for b in boxes):
        return False
    return Field(boxes).grid(start, goal) is None


def fly_through(start, waypoints, tolerance=0.235):
    # Only omit a stop if it lies on the following straight segment.
    # All waypoints remain active in the independent mission monitor.
    out = []
    for i, point in enumerate(waypoints):
        if i + 1 < len(waypoints):
            a = out[-1] if out else start
            delta = np.asarray(waypoints[i + 1]) - a
            u = (np.asarray(point) - a) @ delta / max(delta @ delta, 1.0e-6)
            if 0 < u < 1 and np.linalg.norm(np.asarray(point) - a - u * delta) < tolerance:
                continue
        out.append(np.asarray(point))
    return out


class Planner(rooms.Planner):
    def __init__(self, model, implicit=False):
        super().__init__(model, [model.body(s + "_ankle_roll_link").id for s in ("left", "right")])
        self.implicit = implicit
        self.deadline = 60.0
        self.urgent = False

        self.motion = None
        self.last = None

    def tour(self, start, yaw, boxes, waypoints):
        result = Sequence()
        rubble = sum(b["z_top"] < 0.25 and max(b["half_xy"]) < 0.38 for b in boxes) >= 3
        if rubble:
            waypoints = fly_through(start, waypoints)
        end_posture = None
        for i, point in enumerate(waypoints):
            goal = np.asarray(point)
            route = CostRoute(start, goal, boxes, **PLAY_ROUTE)
            gait = tracks(start, yaw, goal, boxes, extend=True, fast=True) if rubble else None
            if gait is None:
                if any(b["z_top"] <= 0.19 for b in boxes):
                    gait = schedule(route, yaw, boxes)
                else:
                    gait = tour_leg(start, yaw, goal, boxes, route)
                if gait is None:
                    gait = refine(rooms.gait(start, goal, boxes, yaw, route), boxes, goal, self.implicit)
            w = first_walk(gait)
            if end_posture is not None:
                pose = w.posture[0]
                blend = 1 - smooth(np.arange(len(pose)) / 39)
                pose[:, [0, 1, 3]] += blend[:, None] * (end_posture[[0, 1, 3]] - pose[0, [0, 1, 3]])
                w.posture = reference(pose)
            if isinstance(gait, Sequence):
                offset = len(result.loads)
                result.strips.extend((t + offset, part, sensor) for t, part, sensor in gait.strips)
                for (t, part), (n, _) in zip(gait.parts, gait.parts[1:]):
                    result.add(part, n - t)
                w = gait.parts[-1][1]
            result.add(w, len(w.loads) - (90 if i + 1 < len(waypoints) else 0))
            end_posture = w.posture[0][-1]
            yaw = end_posture[2]
            start = w.feet[0][-1, :, :2].mean(0) - 0.034 * direction(yaw)
        return result

    def plan(self, history, boxes, route, prev=None):
        q = history[-1]
        yaw = _yaw(q[3:7])
        start = np.array(q[:2], dtype=float)
        braking = rooms.moving(q)
        if braking:
            advance, side = (0.412, 0.04) if self.implicit else (0.428, 0.051)
            start += advance * direction(yaw) + side * direction(yaw + np.pi / 2)
            if self.implicit:
                yaw += 0.05
        goal = np.asarray(route.goal)
        r = CostRoute(start, goal, boxes, **PLAY_ROUTE)
        if len(getattr(route, "waypoints", [])) > 1:
            g = self.tour(start, yaw, boxes, route.waypoints)
            self.motion = "tour"
        elif not braking and len(boxes) >= 25 and blocked_door(start, goal, boxes):
            terrain = [b if wide_strip(b) else dict(b, z_top=max(0.251, b["z_top"])) for b in boxes]
            r = CostRoute(start, goal, terrain, **PLAY_ROUTE)
            g = schedule(r, yaw, terrain)
            self.motion = "wide"
        elif self.deadline < 10 and not braking:
            g = quick(start, yaw, goal, boxes)
            self.motion = "quick"
        elif (g := tracks(start, yaw, goal, boxes, shin=self.implicit, extend=not braking)) is not None:
            self.motion = "tracks"
        elif any(0 < b["z_top"] <= 0.245 for b in boxes) and not (
            len(boxes) >= 25 and any(0.25 < b["z_top"] < 1.5 for b in boxes)
        ):
            terrain = []
            for b in boxes:
                if b["z_top"] <= 0.245:
                    # The legacy jump scheduler keys on 19 cm. Map higher strips
                    # into the same motion family and provide extra knee room.
                    size = np.array(b["half_xy"])
                    if max(size) > 0.4 and min(size) < 0.2 and b["z_top"] > 0.152:
                        j = np.argmin(size)
                        size[j] = min(0.199, size[j] + (0.019 if self.implicit else 0.048))
                    b = dict(b, half_xy=size.tolist(), z_top=min(0.19, b["z_top"]))
                terrain.append(b)
            r = CostRoute(start, goal, terrain, **PLAY_ROUTE)
            g = schedule(r, yaw, terrain)
            self.motion = "cross"
        else:
            g = rooms.gait(start, goal, boxes, yaw, r)
            if not braking and np.min(g.posture[0][:, 0]) < 0.45 and len(g.loads) > 1070:
                # Consider a longer standing route around low tables before
                # committing to a lengthy crawl. Keep the crouch if unavoidable.
                detour = schedule(r, yaw, boxes)
                if not isinstance(detour, Sequence) and np.min(detour.posture[0][:, 0]) > 0.53:
                    g = detour
            g = refine(g, boxes, goal, self.implicit or braking)
            self.motion = "walk"
        if braking:
            w = first_walk(g)
            if isinstance(g, Sequence):
                w.guard_entry = not self.implicit
            p = w.posture[0]
            blend = 1 - smooth(np.arange(len(p)) / 35)
            p[:, 0] -= 0.051 * blend
            p[:, 3] -= 0.37 * blend
            w.posture = reference(p)
        self.last = g
        plan = stand_plan(q)
        plan.update(gait=g, rule=self.motion)
        return plan


def narrow_brake(q, boxes, nominal):
    """During braking, bring in the wrists on the side facing a nearby wall."""
    if not boxes:
        return nominal
    field = Field(boxes)
    yaw = _yaw(q[3:7])
    side = direction(yaw + np.pi / 2)
    positions = q[:2] + np.outer(np.linspace(0, 0.62, 11), direction(yaw))
    dist, normal = field.query(positions)
    u = nominal.copy()
    for sign, j in [(1, 16), (-1, 23)]:
        near = ((normal @ side) * sign < -0.45) & (field.top > 0.57) & (field.bottom < 1.1)
        gap = np.min(dist[near], initial=2.0)
        weight = smooth((0.425 - gap) / 0.11)
        tuck = sign * weight * np.interp(np.arange(len(u)), [0, 6, 23, 33], [1.0, 0.82, 0.72, 0.55])
        u[:, j] -= 0.32 * tuck
        u[:, j + 1] -= 0.21 * tuck
    return u


class Balance(rooms.Balance):
    def control(self, q, v, gait, tick):
        if gait is BRAKE:
            return self.brake[tick]
        if isinstance(gait, Sequence):
            offset, part = next(pair for pair in reversed(gait.parts) if pair[0] <= tick)
            if isinstance(part, np.ndarray):
                if part is LOW and self.m.dof_damping[6] > 0.0:
                    j = tick - offset
                    if j == 0:
                        self.recovery = TWIN_JUMP
                    if j in (0, 12, 20):
                        self.recovery = landing(self, q, v, self.recovery, j)
                    return self.recovery[j]
                return self.flight(q, part, tick - offset)
            if offset and tick == offset:
                d = self.d
                d.qpos[:] = q
                mj.mj_kinematics(self.m, d)
                r = d.xmat[self.foot_ids].reshape(2, 3, 3)
                soles = d.xpos[self.foot_ids] + 0.035 * (r[:, :, 0] - r[:, :, 2])
                land(part, soles[:, :2])
            gait, tick = part, tick - offset
        # A forecast inside a larger search must not start recursive previews.
        if getattr(gait, "preview_at", -1) == tick and hasattr(self, "effort"):
            from .preview import repair

            repair(self, q, v, gait, tick)
        if getattr(gait, "guard_entry", False):
            if not hasattr(self, "normal"):
                self.normal = self.upper.copy()
            weight = 1.0 - smooth((tick - 94) / 55)
            self.upper[:] = self.normal + weight * (self.tucked - self.normal)
        return super().control(q, v, gait, tick)


class WebTracker(rooms.Tracker):
    def reset(self, q):
        super().reset(q)
        self.ctrl.brake = narrow_brake(q, self.boxes, BRAKE) if self.braking else BRAKE

    def step(self, packet, q, v):
        if self.braking and self.tick < 6:
            # The base tracker holds the stand target for six initial ticks.
            if self.tick == 0:
                self.pred.qvel[:] = v
            if self.tick == 1:
                self.ctrl.sense(self.scan)
            self.stand = self.ctrl.brake[self.tick]
            from g1nav.hl_clean.stack import Tracker

            return Tracker.step(self, (BRAKE, self.tick, packet[2]), q, v)
        return super().step(packet, q, v)


class TwinTracker(rooms.Tracker):
    """WBP implicit-damping G1. The forecast owns independent state. Use the plant noise once."""

    def __init__(self, model, contract, boxes=()):
        self.boxes = boxes
        comp = {
            "pd": {"kp": contract.KP_MJ, "kd": contract.KD_MJ, "effort_limit": contract.EFFORT_MJ},
            "decimation": 4,
        }
        super().__init__(model, comp, "both", None)
        self.ctrl = Balance(model, contract.KP_MJ, contract.KD_MJ)
        self.ctrl.effort = contract.EFFORT_MJ
        self.planner = Planner(model, implicit=True)

    def reset(self, q, v):
        super().reset(q)
        self.pred.qvel[:] = v
        self.brake = narrow_brake(q, self.boxes, TWIN_BRAKE)

    def act(self, feed, q, v, noise):
        self.sample = noise
        return self.step((self.planner.last if self.tick >= 10 else None, self.tick - 10, q[:7]), q, v)

    def step(self, packet, q, v):
        # Implicit damping is already in the WBP dynamics. Only the position
        # spring contributes to the forecast's explicit actuator torque.
        gait, _, odom = packet
        d, ctrl, t, n = self.pred, self.ctrl, self.tick, self.sample
        if t % 15 == 0:
            self.scan = self.rig.observe(q)
            ctrl.sense(self.scan)
        d.qvel[:3] += 45 * (odom[:3] - d.qpos[:3])
        d.qpos[:7] = odom
        r = np.empty(9)
        mj.mju_quat2Mat(r, odom[3:7])
        mj.mju_quatIntegrate(d.qpos[3:7], np.cross(n[61:], -r[6:]), 0.035)
        d.qpos[7:] += 0.10 * (q[7:] + n[:29] - d.qpos[7:])
        d.qvel[6:] += 0.06 * (v[6:] + n[29:58] - d.qvel[6:])
        d.qvel[3:6] += 0.08 * (v[3:6] + n[58:61] - d.qvel[3:6])
        if self.braking and t < len(BRAKE):
            u = self.brake[t]
        else:
            u = ctrl.control(d.qpos, d.qvel, gait, t - len(BRAKE))
        for _ in range(4):
            d.ctrl[:] = np.clip(ctrl.kp * (u - d.qpos[7:]), -self.limits, self.limits)
            mj.mj_step(ctrl.m, d)
        self.tick += 1
        return u
