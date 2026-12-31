"""Candidate validation and foot-placement corrections for both actuator models.

Only the controller's state estimate, the requested motion and known boxes
enter a forecast. The nominal plant and scorer stay in the benchmark process.
"""

from copy import deepcopy
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from g1nav.hl.gait import direction, reference, smooth
from g1nav.hl_clean.schedule import adjust
from g1nav.hl_nav.footholds import tracks
from g1nav.motion.skills.policy import Balance, Policy, make_gait
from g1nav.motion.skills.rubble import traverse

from .geometry import prediction_model


@dataclass
class Prediction:
    tick: float
    foot: int = -1
    normal: np.ndarray | None = None
    link: str = ""


def forecast(m, c, state, gait, landing=False, begin=0, horizon=None):
    """Locate the first unsafe substep in a fresh controller and data buffer."""
    obs = np.array([m.geom(i).name.startswith("obstacle_") for i in range(m.ngeom)])
    explicit = getattr(c, "explicit", False)
    if explicit:
        from g1nav.hl_nav.policy import Balance as WebBalance

        ctrl = WebBalance(m, c.KP_MJ, c.KD_MJ)
        ctrl.near = c.near.copy()
        ctrl.arms = c.arms.copy()
        ctrl.guarded = 0
    else:
        ctrl = Balance(m, c.KP_MJ, c.KD_MJ)
    d = mj.MjData(m)
    d.qpos[:], d.qvel[:] = state.qpos, state.qvel
    duration = min(len(gait.loads) - 1, getattr(c, "stop", len(gait.loads)))
    if horizon is not None:
        duration = min(duration, begin + horizon)
    for tick in range(begin, duration):
        if landing:
            from g1nav.hl.controller import Controller

            ctrl.tucked[3:7] = [-0.52, 0.11, -0.12, -0.81]
            ctrl.tucked[10:14] = ctrl.tucked[3:7] * [1, -1, -1, 1]
            u = Controller.control(ctrl, d.qpos, d.qvel, gait, tick)
        else:
            u = ctrl.control(d.qpos, d.qvel, gait, tick)
        for _ in range(4):
            torque = c.KP_MJ * (u - d.qpos[7:])
            if explicit:
                torque -= c.KD_MJ * d.qvel[6:]
            d.ctrl[:] = np.clip(torque, -c.EFFORT_MJ, c.EFFORT_MJ)
            mj.mj_step(m, d)
            if d.qpos[2] < 0.40 or np.dot(d.qpos[4:6], d.qpos[4:6]) > 0.205:
                return Prediction(tick, link="balance")
            if not d.ncon or not obs[d.contact.geom].any():
                continue
            for contact in d.contact:
                i, j = contact.geom
                if not (obs[i] or obs[j]):
                    continue
                robot = j if obs[i] else i
                link = m.body(m.geom_bodyid[robot]).name
                foot = int(link.startswith("right")) if "ankle" in link or "knee" in link else -1
                away = contact.frame[:2].copy() * (1 if obs[i] else -1)
                return Prediction(tick, foot, away, link)
    return Prediction(np.inf)


def swing_window(g, foot, tick):
    """Translate just the support involved in a collision. Keep the foot planted.

    The weight changes only during this foot's swings. Include both adjacent
    supports for a mid-swing conflict, otherwise use one landing.
    """
    moving = g.moving[:, foot]
    starts = np.flatnonzero(np.diff(moving.astype(int), prepend=0) > 0)
    stops = np.flatnonzero(np.diff(moving.astype(int), append=0) < 0) + 1
    if not len(starts) or starts[0] > tick:
        return None
    j = np.searchsorted(starts, tick, side="right") - 1
    first = j
    if tick < stops[j] and j > 0:
        first -= 1
    time = np.arange(len(moving))
    window = smooth((time - starts[first]) / (stops[first] - starts[first]))
    if j + 1 < len(starts):
        window *= 1 - smooth((time - starts[j + 1]) / (stops[j + 1] - starts[j + 1]))
    return window


def repair(m, c, state, gait, event):
    """Attempt a bounded change to the footholds, accepting longer safe motion."""
    if event.foot < 0:
        return gait, event
    k, j = event.tick, event.foot
    wt = swing_window(gait, j, k)
    if wt is None:
        return gait, event
    along = direction(gait.posture[0][k, 2])
    side = np.array([-along[1], along[0]])
    normal = event.normal
    if np.linalg.norm(normal) < 0.3:
        normal = side * (-1) ** j
    normal = normal / np.linalg.norm(normal)
    best, score = gait, event
    for delta in (
        0.022 * normal,
        0.044 * normal,
        0.069 * normal,
        0.043 * side,
        -0.043 * side,
        0.042 * along,
        -0.042 * along,
    ):
        shift = np.zeros_like(gait.feet[0][:, :, :2])
        shift[:, j, :] = wt[:, None] * delta
        candidate = deepcopy(gait)
        adjust(candidate, shift)
        check = forecast(m, c, state, candidate)
        if check.tick > score.tick:
            best, score = candidate, check
            if not np.isfinite(score.tick):
                break
    return best, score


def clearance_model(scene, boxes):
    # Leave a buffer for unobserved state errors and imperfect stance tracking.
    expanded = []
    for b in boxes:
        if b["z_top"] < 0.25:
            b = dict(
                b,
                half_xy=(np.asarray(b["half_xy"]) + 0.009).tolist(),
                z_top=b["z_top"] + 0.005,
            )
        expanded.append(b)
    return prediction_model(scene, expanded)


class Adaptive(Policy):
    def reset(self, qpos, qvel):
        self.landing_model = None
        super().reset(qpos, qvel)

    def act(self, feed, qpos, qvel, obs_noise):
        from g1nav.motion.skills.policy import BRAKE

        if getattr(self.g, "launch", None):
            offset, walk = self.g.parts[-1]
            tick = self.tick - len(BRAKE) - offset
            # Recheck during double support, after each of the first four
            # post-flight swings. The lateral velocity estimate now reflects
            # the actual impulse delivered by the floor.
            if (
                2 <= tick < len(walk.loads)
                and walk.moving[tick - 2].any()
                and not walk.moving[tick - 1].any()
            ):
                count = np.count_nonzero(np.diff(walk.moving[:tick].any(1).astype(int)) == -1)
                if count <= 4:
                    self.catch_drift(walk, tick)
                elif self.landing_model is not None:
                    self.landing_model = None
        return super().act(feed, qpos, qvel, obs_noise)

    def catch_drift(self, g, t):
        if self.landing_model is None:
            self.landing_model = prediction_model(self.scene, self.boxes)

        def safe(candidate):
            event = forecast(
                self.landing_model,
                self.c,
                self.pred,
                candidate,
                landing=True,
                begin=t,
                horizon=135,
            )
            return np.isinf(event.tick)

        if safe(g):
            return
        # Moving a foot in the direction of a fall can dissipate lateral
        # momentum. Keep both directions available until a rollout succeeds.
        side = direction(g.posture[0][t, 2] + np.pi / 2)
        counts = g.moving.cumsum(0)
        advances = counts - counts[t]
        wt = smooth(advances / 13) * (1 - smooth((advances - 22) / 50))
        for dx in (-0.034, 0.034, -0.062, 0.062, -0.10, 0.10):
            candidate = deepcopy(g)
            adjust(candidate, wt[:, :, None] * dx * side)
            if safe(candidate):
                g.__dict__.update(candidate.__dict__)
                return

    def plan(self, d):
        low = [b for b in self.boxes if 0 < b["z_top"] < 0.25]
        stones = (
            len(low) >= 3
            and max(max(b["half_xy"]) for b in low) < 0.38
            and all(b["z_top"] < 0.25 or b["z_top"] > 1.6 for b in self.boxes)
        )
        if not stones:
            super().plan(d)
            if hasattr(self.g, "posture") and np.min(self.g.posture[0][:, 0]) < 0.55:
                self.check_crouch(d)
            return

        mj.mj_kinematics(self.m, d)
        feet = self.ctrl.foot_ids
        r = d.xmat[feet].reshape(2, 3, 3)
        soles = d.xpos[feet] + 0.035 * (r[:, :, 0] - r[:, :, 2])
        start = soles[:, :2].mean(0) - 0.034 * direction(self.yaw)
        model = clearance_model(self.scene, self.boxes)
        best = Prediction(-1)
        for angle in [0.0, None, -0.11, 0.11, -0.08, 0.08, -0.045, 0.045, 0.0]:
            try:
                if angle is None:
                    g = tracks(start, self.yaw, self.goal, self.boxes)
                    if g is None:
                        continue
                elif self.g is None:
                    g = make_gait(start, self.goal, self.boxes, self.yaw)
                else:
                    g = traverse(
                        start,
                        self.goal,
                        self.boxes,
                        self.yaw,
                        low,
                        angle,
                        adaptive=True,
                    )
            except ValueError:
                continue
            self.align(g, soles, d)
            prediction = forecast(model, self.c, d, g)
            if prediction.tick > best.tick:
                self.g, best = g, prediction
            if not np.isfinite(best.tick):
                return
        if self.g is None:
            return super().plan(d)
        for _ in range(2):
            old = best.tick
            self.g, best = repair(model, self.c, d, self.g, best)
            if best.tick <= old or not np.isfinite(best.tick):
                break
        # If the clearance buffer is infeasible, guard against physical contact.
        if np.isfinite(best.tick):
            real = prediction_model(self.scene, self.boxes)
            contact = forecast(real, self.c, d, self.g)
            if np.isfinite(contact.tick):
                self.g, _ = repair(real, self.c, d, self.g, contact)

    def check_crouch(self, d):
        model = prediction_model(self.scene, self.boxes)
        check = forecast(model, self.c, d, self.g)
        if np.isinf(check.tick):
            return
        # Blend a small posture change around the lowest part of the crawl.
        for dz, dp in [(0.022, -0.03), (-0.016, 0.02), (0.045, -0.062), (0.008, 0.028)]:
            g = deepcopy(self.g)
            post = g.posture[0]
            effect = smooth((0.59 - post[:, 0]) / 0.11)
            post[:, [0, 1]] += effect[:, None] * np.array([dz, dp])
            g.posture = reference(post)
            if np.isinf(forecast(model, self.c, d, g).tick):
                self.g = g
                return


def side_steps(gait, event):
    """Shift both upcoming support locations away from a predicted torso contact."""
    if event.normal is None or np.linalg.norm(event.normal) < 0.2:
        return
    normal = event.normal / np.linalg.norm(event.normal)
    weights = np.zeros_like(gait.loads)
    for foot in (0, 1):
        steps = np.cumsum(gait.moving[:, foot])
        offset = steps - steps[event.tick]
        weights[:, foot] = smooth((offset + 40) / 30) * smooth((53 - offset) / 39) * smooth(steps / 23)
    for amount in (0.055, 0.095, 0.145):
        g = deepcopy(gait)
        adjust(g, weights[:, :, None] * amount * normal)
        yield g


def alternatives(tracker, gait, event):
    """Offer candidate support changes, keeping the original navigation command."""
    from g1nav.hl_clean.schedule import land
    from g1nav.hl_rooms import stack as rooms
    from g1nav.route import PLAY_ROUTE, CostRoute

    boxes = tracker.boxes
    goal = tracker.planner.destination
    floor = [b for b in boxes if b["z_top"] < 0.25]
    yaw = gait.posture[0][0, 2]
    state = tracker.pred
    mj.mj_kinematics(tracker.ctrl.m, state)
    ids = tracker.ctrl.foot_ids
    r = state.xmat[ids].reshape(2, 3, 3)
    feet = state.xpos[ids] + 0.035 * (r[:, :, 0] - r[:, :, 2])
    start = feet[:, :2].mean(0) - 0.034 * direction(yaw)

    def bind(g):
        land(g, feet[:, :2])
        post = g.posture[0]
        weight = 1 - smooth(np.arange(len(post)) / 38)
        begin = [state.qpos[2], np.arcsin(-state.xmat[1, 6]), state.qpos[21]]
        post[:, [0, 1, 3]] += weight[:, None] * (begin - post[0, [0, 1, 3]])
        g.posture = reference(post)
        return g

    if not gait.compact:
        compact = deepcopy(gait)
        compact.compact = True
        yield compact
    yield from side_steps(gait, event)
    if len(floor) >= 3 and max(max(b["half_xy"]) for b in floor) < 0.38:
        track = tracks(start, yaw, goal, boxes)
        if track is not None:
            yield bind(track)
        for angle in [-0.08, 0.08, -0.11, 0.11, -0.04, 0.04]:
            try:
                yield bind(traverse(start, goal, boxes, yaw, floor, angle))
            except ValueError:
                continue
    if not floor or any(0.25 < b["z_top"] < 1.55 for b in boxes):
        for pad in [0.024, 0.052, 0.088]:
            margins = [dict(b, half_xy=(np.asarray(b["half_xy"]) + pad).tolist()) for b in boxes]
            path = CostRoute(start, goal, margins, **PLAY_ROUTE)
            try:
                yield bind(rooms.gait(start, goal, margins, yaw, path))
            except ValueError:
                continue


def verify_walk(tracker, gait):
    """At gait activation, check a walk from estimated pose and velocity.

    Retain the original reference unless a replacement is clear throughout
    the forecast. Do not replan ordered gate traversals or launch sequences.
    """
    from types import SimpleNamespace

    if tracker.planner.restricted:
        return
    prefix = tracker.braking and bool(getattr(gait, "strips", None))
    if not prefix and not hasattr(gait, "posture"):
        return
    boxes = tracker.boxes
    small = any(b["z_top"] < 0.25 and max(b["half_xy"]) < 0.4 for b in boxes)
    clutter = any(0.25 < b["z_top"] < 1.55 for b in boxes)
    if not (small or clutter or prefix or tracker.planner.continuing):
        return
    c = SimpleNamespace(
        explicit=True,
        KP_MJ=tracker.ctrl.kp,
        KD_MJ=tracker.ctrl.kd,
        EFFORT_MJ=tracker.limits,
        near=tracker.ctrl.near,
        arms=tracker.ctrl.arms,
    )
    m = tracker.ctrl.m
    d = tracker.pred
    if prefix:
        # Leave the last two steps, takeoff and flight exactly as planned.
        c.stop = max(0, gait.parts[1][0] - 105)
        gait = gait.parts[0][1]
    event = forecast(m, c, d, gait)
    if np.isinf(event.tick):
        return
    if prefix:
        for candidate in side_steps(gait, event):
            if not np.allclose(candidate.feet[0][c.stop :], gait.feet[0][c.stop :]):
                continue
            if np.isinf(forecast(m, c, d, candidate).tick):
                gait.__dict__.update(candidate.__dict__)
                break
        return
    g, check = repair(m, c, d, gait, event)
    if not np.isinf(check.tick):
        for candidate in alternatives(tracker, gait, event):
            if len(candidate.loads) * 0.02 - 2.0 > tracker.planner.deadline:
                continue
            if np.isinf(forecast(m, c, d, candidate).tick):
                g = candidate
                break
        else:
            return
    # Packet and tracker deliberately point to the same reference object.
    gait.__dict__.clear()
    gait.__dict__.update(g.__dict__)
