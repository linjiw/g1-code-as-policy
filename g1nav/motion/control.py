"""Geometry-based G1 navigation policy. No episode, layout, benchmark or seed keys."""

import numpy as np

from g1nav.hl_clean.schedule import schedule
from g1nav.hl_nav import policy as base
from g1nav.hl_rooms import stack as rooms
from g1nav.loop import _yaw, stand_plan
from g1nav.motion.motion import (
    deadline_walk,
    goal_support,
    guarded_brake,
    interior_goal,
    pace,
    passage,
)
from g1nav.motion.recovery import Adaptive, verify_walk
from g1nav.motion.skills.web_policy import WebPlanner, pass_gates
from g1nav.motion.sprint import expedite
from g1nav.route import PLAY_ROUTE, CostRoute


class Planner(WebPlanner):
    def tour(self, start, yaw, boxes, waypoints):
        g = pace(super().tour(start, yaw, boxes, waypoints), self.deadline)
        fast = expedite(start, yaw, boxes, waypoints, self.deadline, g)
        if fast is not g:
            return fast
        return deadline_walk(self, self.initial, yaw, boxes, waypoints, g)

    def plan(self, history, boxes, route, prev=None):
        q = self.initial = history[-1]
        self.destination = np.asarray(route.goal, float)
        self.continuing = self.last is not None
        self.restricted = (
            bool(getattr(route, "gates", None))
            or len(getattr(route, "waypoints", ())) > 1
            or self.deadline < 10
        )
        if self.last is not None:
            return rooms.Planner.plan(self, history, boxes, route, prev)
        floor = [b for b in boxes if b["z_top"] < 0.25]
        multi = len(getattr(route, "waypoints", ())) > 1
        if multi:
            self.last = passage(self.model, self.pd, q, boxes, route.waypoints, self.deadline)
            if self.last is not None:
                self.motion = "out-and-back"
                return dict(stand_plan(q), gait=self.last, rule=self.motion)
            return base.Planner.plan(self, history, boxes, route, prev)
        if (
            not rooms.moving(q)
            and self.deadline >= 10
            and (len(boxes) >= 25 and any(0.25 < b["z_top"] < 1.5 for b in boxes))
        ):
            # Low blocks in clutter can be bypassed. Do not force a jump.
            r = CostRoute(q[:2].astype(float), np.asarray(route.goal), boxes, **PLAY_ROUTE)
            pass_gates(r, boxes, getattr(route, "gates", []))
            self.last = schedule(r, _yaw(q[3:7]), boxes)
            self.motion = "bypass"
            return dict(stand_plan(q), gait=self.last, rule=self.motion)
        if (
            len(floor) >= 3
            and max(max(b["half_xy"]) for b in floor) < 0.38
            and all(b["z_top"] < 0.25 or b["z_top"] > 1.6 for b in boxes)
        ):
            try:
                result = super().plan(history, boxes, route, prev)
                if self.motion == "footholds" and not rooms.moving(q) and not self.restricted:
                    self.last = result["gait"] = interior_goal(
                        self, q, boxes, floor, self.destination, self.last
                    )
                return result
            except ValueError:
                pass
        if getattr(route, "gates", None) and not rooms.moving(q):
            plan = super().plan(history, boxes, route, prev)
            g = pace(self.last, self.deadline)
            plan["gait"] = self.last = deadline_walk(
                self, q, _yaw(q[3:7]), boxes, [route.goal], g, keep_route=True
            )
            return plan
        if rooms.moving(q) and not floor:
            from types import SimpleNamespace

            route = SimpleNamespace(goal=goal_support(np.asarray(route.goal), q[:2], boxes))
        plan = base.Planner.plan(self, history, boxes, route, prev)
        if not rooms.moving(q) and self.motion in ("quick", "cross"):
            g = pace(self.last, self.deadline)
            plan["gait"] = self.last = deadline_walk(self, q, _yaw(q[3:7]), boxes, [route.goal], g)
        return plan


class Tracker(base.WebTracker):
    def step(self, packet, q, v):
        if self.tick == 0 and self.braking and self.ctrl.brake is not base.BRAKE:
            original = self.ctrl.brake
            self.ctrl.brake = guarded_brake(self.ctrl.m, q, v, self.ctrl, self.limits)
            self.adjusted = self.ctrl.brake is not original
        if self.tick == len(base.BRAKE) and getattr(self, "adjusted", False) and self.current is not None:
            import mujoco as mj

            d = self.ctrl.d
            d.qpos[:] = q
            mj.mj_kinematics(self.ctrl.m, d)
            ids = self.ctrl.foot_ids
            R = d.xmat[ids].reshape(2, 3, 3)
            feet = d.xpos[ids] + 0.035 * (R[:, :, 0] - R[:, :, 2])
            g = base.first_walk(self.current)
            from g1nav.hl.gait import reference, smooth
            from g1nav.hl_clean.schedule import adjust

            # Replan the first support transfers away from the wall. Move each
            # reference only during its swing, never during stance.
            shift = np.zeros_like(g.feet[0][:, :, :2])
            from g1nav.hl_rooms.route import Field

            gap, normal = Field(self.boxes).query(feet[:, :2].mean(0)[None])
            k = gap[0].argmin()
            escape = normal[0, k] * np.clip(0.41 - gap[0, k], 0, 0.16)
            for j in (0, 1):
                dxy = feet[j, :2] - g.feet[0][0, j, :2]
                swings = np.cumsum(g.moving[:, j])
                shift[:, j, :] = (1.0 - smooth(swings / 49))[:, None] * dxy
                ramp = smooth(swings / 32) * (1 - smooth((swings - 46) / 55))
                shift[:, j, :] += ramp[:, None] * escape
            adjust(g, shift)
            posture = g.posture[0]
            time = np.arange(len(posture))
            gain = smooth(time / 35) * (1 - smooth((time - 146) / 45))
            posture[:, [0, 1, 3]] += gain[:, None] * ([0.692, 0.13, 0.11] - posture[:, [0, 1, 3]])
            g.posture = reference(posture)
            g.guard_entry = True
            self.guarded_gait = g
            self.default_compact = g.compact
            g.compact = True
        if hasattr(self, "guarded_gait") and self.tick == len(base.BRAKE) + 172:
            self.guarded_gait.compact = self.default_compact
        active = packet[0]
        if (
            active is not None
            and (not self.braking or self.tick >= len(base.BRAKE))
            and active is not getattr(self, "reviewed", None)
        ):
            verify_walk(self, active)
            self.reviewed = active
        return super().step(packet, q, v)


class TwinTracker(Adaptive):
    """Adapt the implicit-damping controller to the same goal interface."""

    def __init__(self, model, contract, boxes):
        self.scene = model
        self.c = contract
        self.boxes = boxes
        self.planner = TwinGoal(self)


class TwinGoal:
    motion = "brake+plan"

    def __init__(self, tracker):
        self.tracker = tracker

    def plan(self, history, boxes, route, prev=None):
        self.tracker.goal = np.asarray(route.goal, float)
