"""Choose the appropriate walking, jumping or running controller for the explicit-damping body."""

import numpy as np

from g1nav.hl.gait import Gait, direction, reference, smooth
from g1nav.hl.path import arc_length
from g1nav.hl_clean.schedule import Sequence, schedule
from g1nav.hl_nav.policy import Planner
from g1nav.hl_rooms.stack import moving
from g1nav.loop import _yaw, stand_plan
from g1nav.motion.skills.rubble import traverse
from g1nav.route import PLAY_ROUTE, CostRoute


def pass_gates(path, boxes, gates):
    # A shortest path can reach the goal on the wrong side of an ordered gate.
    # Insert a short perpendicular segment only if the nominal polyline misses.
    if not gates:
        return
    pieces = []
    cursor = path.start
    previous = 0
    for gate in gates:
        a, b = np.array(gate["a"]), np.array(gate["b"])
        length = np.linalg.norm(b - a)
        along = (b - a) / length
        n = np.array([-along[1], along[0]])
        x = (path.path - a) @ n
        hits = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
        passed = False
        for i in hits[hits >= previous]:
            f = -x[i] / (x[i + 1] - x[i])
            xy = path.path[i] * (1 - f) + path.path[i + 1] * f
            if 0.10 <= (xy - a) @ along <= length - 0.10:
                previous = i
                passed = True
                break
        if passed:
            continue
        center = (a + b) / 2
        enter, leave = center - 0.35 * n, center + 0.35 * n
        pieces.extend([CostRoute(cursor, enter, boxes, **PLAY_ROUTE).path, leave[None]])
        cursor = leave
    if pieces:
        pieces.append(CostRoute(cursor, path.goal, boxes, **PLAY_ROUTE).path[1:])
        path.path = np.vstack(pieces)
        path.arc = arc_length(path.path)


class WebPlanner(Planner):
    def plan(self, history, boxes, route, prev=None):
        q = history[-1]
        braking = moving(q)
        start = q[:2].astype(float)
        yaw = _yaw(q[3:7])
        goal = np.array(route.goal, float)
        floor = [b for b in boxes if b["z_top"] < 0.25]
        if self.urgent or self.deadline < 10:
            return super().plan(history, boxes, route, prev)
        if (
            len(floor) >= 3
            and max(max(b["half_xy"]) for b in floor) < 0.38
            and all(b["z_top"] < 0.25 or b["z_top"] > 1.6 for b in boxes)
        ):
            if braking:
                start += 0.428 * direction(yaw) + 0.051 * direction(yaw + np.pi / 2)
            g = traverse(start, goal, boxes, yaw, floor)
            self.motion = "footholds"
            if braking:
                p = g.posture[0]
                p[:, [0, 3]] -= (1 - smooth(np.arange(len(p)) / 35))[:, None] * [
                    0.051,
                    0.37,
                ]
                g.posture = reference(p)
        elif not braking:
            path = CostRoute(start, goal, boxes, **PLAY_ROUTE)
            if path.hard_used is None and not floor and boxes and all(b["z_top"] > 1.7 for b in boxes):
                g = Gait(start, yaw, [], 0.74, 0.03, 0.04)
                self.motion = "blocked"
            else:
                pass_gates(path, boxes, getattr(route, "gates", []))
                g = schedule(path, yaw, boxes)
                self.motion = "clearance"
        else:
            plan = super().plan(history, boxes, route, prev)
            if isinstance(plan["gait"], Sequence):
                plan["gait"].guard = True
            return plan
        self.last = g
        return dict(stand_plan(q), gait=g, rule=self.motion)
