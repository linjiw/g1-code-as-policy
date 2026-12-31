"""One speed command for standing starts, in-motion starts and continuous missions."""

import numpy as np

from g1nav.hl.gait import DT, Gait, direction, reference, smooth
from g1nav.hl.stack import Stack as Physics
from g1nav.hl_clean.schedule import Sequence, land, schedule
from g1nav.hl_nav import policy as terrain
from g1nav.hl_rooms.route import Field
from g1nav.hl_rooms.stack import gait, moving
from g1nav.loop import _yaw, stand_plan

from . import inertial
from .clearance import risk_intervals, watch
from .finish import approach, exit_crouch, release_lean, settle
from .guard import Protected, WebTracker, wall
from .landing import Crossings
from .library import control, motion
from .pace import Route, cadence, fast_path, recover_time
from .rangefinder import Rangefinder
from .run import SPRINT_GAINS, launch
from .terrain import rubble, steer_brake
from .tour import continuous, near_edge


def clear_for_standing(candidate, boxes):
    """Check the upper-body sweep before replacing a deep crouch by a detour."""
    obstacles = [b for b in boxes if b["z_bottom"] < 1.02]
    if not obstacles:
        return True
    feet = candidate.feet[0][::3, :, :2].mean(1)
    # A bent torso can lead its supporting feet. Sample both the stance
    # center and the forward projection of the chest in the current heading.
    ahead = feet + 0.13 * direction(candidate.posture[0][::3, 2])
    gap, _ = Field(obstacles).query(np.vstack([feet, ahead]))
    return gap.min() >= 0.220


class Planner(control.Planner):
    def __init__(self, model, speed, implicit=False):
        super().__init__(model, implicit)
        if not np.isfinite(speed) or not 0.45 <= speed <= 1.6:
            raise ValueError("cruise speed must be between 0.45 and 1.60 m/s")
        self.speed = speed
        self.arrival = None
        self.ordered = False

    def entry(self, q, yaw, braking):
        if self.last is not None:
            return self.sole_origin(q, yaw), yaw
        if self.arrival is not None:
            angle = _yaw(self.arrival[3:7])
            return self.sole_origin(self.arrival, angle), angle
        start = q[:2].astype(float)
        if braking:
            a, b = (0.412, 0.04) if self.implicit else (0.428, 0.051)
            start += a * direction(yaw) + b * direction(yaw + np.pi / 2)
            yaw += 0.05 if self.implicit else 0
        return start, yaw

    def blend(self, g, q, braking):
        w = terrain.first_walk(g)
        pose = w.posture[0]
        ticks = np.arange(len(pose))
        if self.last is not None:
            land(w, self.soles)
            weight = 1 - smooth((ticks - 7) / 40)
            state = np.array([q[2], np.arcsin(-self.data.xmat[1, 6]), q[21]])
            pose[:, [0, 1, 3]] += weight[:, None] * (state - pose[0, [0, 1, 3]])
            if not hasattr(w, "twist"):
                w.twist = np.zeros(len(pose))
            w.twist += weight * (q[19] / 1.54 - w.twist[0])
        elif self.arrival is not None:
            land(w, self.soles)
            weight = 1 - smooth(ticks / 35)
            pose[:, [0, 1, 3]] += weight[:, None] * (
                np.array([self.arrival[2], np.arcsin(-self.data.xmat[1, 6]), self.arrival[21]])
                - pose[0, [0, 1, 3]]
            )
        elif braking:
            weight = 1 - smooth(ticks / 35)
            pose[:, 0] -= 0.051 * weight
            pose[:, 3] -= 0.37 * weight
        else:
            return
        w.posture = reference(pose)

    def tour(self, start, yaw, boxes, waypoints):
        g = super().tour(start, yaw, boxes, waypoints)
        if isinstance(g, Sequence) and (len(g.loads) - 100) * DT > self.deadline + 1:
            # Keep each flight pulse intact. Shorten walking only if all
            # original waypoints are visited by the model in order.
            target = np.asarray(waypoints)
            ratio = np.clip((self.deadline / DT - 145) / (len(g.loads) - 245), 0.58, 0.965)
            for scale in (ratio, max(0.54, ratio - 0.05)):
                candidate = motion.retime_tour(g, scale)
                count, _ = motion.progress(
                    self.model, self.pd, self.initial, candidate, target, self.deadline
                )
                if count == len(target):
                    return candidate
        return continuous(self, start, yaw, boxes, waypoints, g)

    def plan(self, history, boxes, route, prev=None):
        q = history[-1]
        braking = self.last is None and moving(q)
        start, yaw = self.entry(q, _yaw(q[3:7]), braking)
        goal = np.asarray(route.goal)
        # A new foothold search at brake release can take more strides than
        # the initial route. A delivery refresh must not restart its clock.
        if getattr(self.last, "in_transit", False) and np.array_equal(goal, self.destination):
            return dict(stand_plan(q), gait=self.last, rule=self.motion)
        self.destination = goal
        self.ordered = bool(getattr(route, "gates", None))
        self.continuing = self.last is not None
        self.restricted = (
            bool(getattr(route, "gates", None))
            or len(getattr(route, "waypoints", [])) > 1
            or self.deadline < 12
        )
        path = Route(start, goal, boxes)
        raised = any(0 < b["z_top"] <= 0.245 for b in boxes)
        if self.deadline < 12 and len(boxes) == 1 and raised:
            g = launch(start, yaw, goal, boxes[0], self.deadline, braking)
            self.motion = "sprint" if hasattr(g, "release") else "bypass"
        elif (
            not braking
            and not self.implicit
            and not self.restricted
            and boxes
            and all(b["z_top"] >= 1.9 and b["z_bottom"] < 0.05 for b in boxes)
            and Field(boxes).grid(start, goal) is None
        ):
            # A disconnected room has no safe walking route. Keep balancing
            # and let the unchanged mission timer expire.
            g = Gait(start, yaw, [], 0.74, 0.03, 0.04)
            self.motion = "hold"
        elif not self.implicit and (raised or self.restricted):
            plan = super().plan(history, boxes, route, prev)
            if self.motion == "walk" and not self.restricted:
                settle(self.last, boxes, goal)
            if self.motion == "cross" and not braking and not self.restricted:
                plan["gait"] = self.last = near_edge(self, q, boxes, goal, self.last)
            return plan
        elif raised:
            plan = terrain.Planner.plan(self, history, boxes, route, prev)
            if self.motion == "walk":
                settle(self.last, boxes, goal)
                risk_intervals(self.last, boxes)
            return plan
        else:
            g = fast_path(path, yaw, self.speed, self.deadline)
            if g is None:
                g = gait(start, goal, boxes, yaw, path)
                if braking and len(boxes) < 24 and (not self.implicit or self.speed < 0.95):
                    g = cadence(g, self.speed, self.deadline)
                if not braking and len(g.loads) > 960 and g.posture[0][:, 0].min() < 0.54:
                    detour = schedule(path, yaw, boxes)
                    if (
                        not isinstance(detour, Sequence)
                        and detour.posture[0][:, 0].min() > 0.53
                        and clear_for_standing(detour, boxes)
                    ):
                        g = detour
                # Reserve part of terminal support for settling at the goal.
                if not braking and (len(g.loads) - 28) * DT > self.deadline:
                    g = recover_time(g)
                if braking:
                    g = terrain.refine(g, boxes, goal, True)
                # Rise outside a low passage on forward starts. Turning in place
                # or resuming a previous leg uses the original posture blend.
                elif (
                    self.last is None
                    and direction(yaw) @ (goal - start) > 0.7 * np.linalg.norm(goal - start)
                    and g.posture[0][:, 0].min() < 0.52
                ):
                    g = terrain.refine(g, boxes, goal, self.implicit)
                self.motion = "guard"
            else:
                self.motion = "cruise"
        if self.motion not in ("bypass", "sprint"):
            self.blend(g, q, braking)
        if self.motion == "guard" and not self.continuing:
            exit_crouch(g, boxes, advance=9 if self.implicit else 17)
            if not self.implicit and not self.restricted:
                settle(g, boxes, goal)
        if self.implicit and self.motion == "guard":
            settle(g, boxes, goal)
            if hasattr(g, "twist") and g.posture[0][:, 0].min() > 0.55:
                # Hold a narrow shoulder profile until the trailing wrist
                # has cleared the jamb. Do not delay a low-ceiling crouch.
                t = np.arange(len(g.twist))
                hold = g.twist[np.maximum(0, t - 36)]
                g.twist = np.maximum(g.twist, hold)
            if braking and wall(q, boxes):
                release_lean(g, boxes)
            risk_intervals(g, boxes)
        self.last = g
        return dict(stand_plan(q), gait=g, rule=self.motion)


class Stack(Physics):
    def __init__(self, boxes, deadline=60.0, speed=0.8, mode="both", scan_source=None):
        super().__init__(boxes)
        self.boxes, self.mode, self.scan_source = boxes, mode, scan_source
        self.planner = Planner(self.model, speed)
        self.planner.deadline = deadline
        self.planner.pd = self.comp["pd"]

    def make_tracker(self):
        t = self.tracker = WebTracker(self.model, self.comp, self.mode, self.scan_source)
        if self.planner.deadline < 12 and len(self.boxes) == 1 and 0 < self.boxes[0]["z_top"] <= 0.245:
            t.running = True
            t.gains = SPRINT_GAINS
        t.planner = self.planner
        t.boxes = self.boxes
        t.rig = Rangefinder(self.model, self.mode)
        t.ctrl = Protected(self.model, t.ctrl.kp, t.ctrl.kd)
        t.ctrl.effort = t.limits
        return t


class FlatTracker(terrain.TwinTracker):
    def __init__(self, model, contract, boxes=(), speed=0.8):
        super().__init__(model, contract, boxes)
        self.rig = Rangefinder(model)
        self.ctrl = Protected(model, contract.KP_MJ, contract.KD_MJ)
        self.ctrl.effort = contract.EFFORT_MJ
        self.planner = Planner(model, speed, implicit=True)

    def step(self, packet, q, v):
        from g1nav.hl_rooms.brake import BRAKE

        # With a lateral brake, keep one velocity observer across the entire
        # walk. Switching back in mid-swing destabilizes tight turns.
        if self.planner.arrival is not None and self.braking:
            if self.tick % 15 == 0:
                self.scan = self.rig.observe(q)
                self.ctrl.sense(self.scan)
            inertial.correct(self.pred, packet[2], 0.94)
            t = self.tick - len(BRAKE)
            if t < 0:
                targets = self.brake[self.tick]
            else:
                approach(self, packet[0], t)
                watch(self.ctrl.m, self.ctrl, self.pred, packet[0], t, True)
                targets = self.ctrl.control(self.pred.qpos, self.pred.qvel, packet[0], t)
            return inertial.predict(self, targets, self.limits)

        approach(self, packet[0], self.tick - len(BRAKE))
        watch(self.ctrl.m, self.ctrl, self.pred, packet[0], self.tick - len(BRAKE), True)
        return super().step(packet, q, v)

    def reset(self, q, v):
        super().reset(q, v)
        self.ctrl.guard = wall(q, self.boxes) if self.braking else 0
        self.planner.arrival = None
        if self.braking:
            steer_brake(self, q, v)


def TwinTracker(model, contract, boxes=(), speed=0.8):
    low = [b for b in boxes if 0 < b["z_top"] <= 0.245]
    if rubble(boxes) is not None or (
        low and all(max(b["half_xy"]) > 0.4 for b in low) and not any(0.25 < b["z_top"] < 1.4 for b in boxes)
    ):
        return Crossings(model, contract, boxes)
    return FlatTracker(model, contract, boxes, speed)
