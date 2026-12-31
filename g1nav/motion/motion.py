"""Retiming and continuous passage preparation, without changing the plant clock."""

from copy import copy

import numpy as np
from scipy.interpolate import CubicSpline

from g1nav.hl.gait import DT, reference
from g1nav.hl_clean.schedule import Sequence
from g1nav.motion.skills.rubble import traverse


def sample(gait, clock):
    """Resample references in physical time, then solve the COM preview again."""
    g = copy(gait)
    idx = np.arange(len(gait.loads))

    def curve(a):
        return CubicSpline(idx, a)(clock)

    g.feet = reference(curve(gait.feet[0]))
    g.posture = reference(curve(gait.posture[0]))
    if hasattr(gait, "twist"):
        g.twist = curve(gait.twist)
    g.omega = curve(gait.omega)
    g.moving = gait.moving[np.rint(clock).astype(int)].copy()
    g.loads = np.clip(curve(gait.loads), 0, 1)
    # Preserve any scheduled takeoff offset relative to the contact centroid.
    shift = gait.zmp - (gait.feet[0][:, :, :3] * gait.loads[:, :, None]).sum(axis=1)
    g.zmp = (g.feet[0][:, :, :3] * g.loads[:, :, None]).sum(axis=1) + curve(shift)
    g.dcm = g.zmp[:, :2].copy()
    decay = np.exp(-DT * g.omega)
    for i in range(len(clock) - 2, -1, -1):
        g.dcm[i] += decay[i] * (g.dcm[i + 1] - g.dcm[i])
    # Scheduled launch has a velocity target in addition to pressure preview.
    if np.linalg.norm(gait.dcm[-1] - gait.zmp[-1, :2]) > 0.1:
        g.dcm[-49:] += gait.dcm[-1] - gait.zmp[-1, :2]
    return g


def pace(gait, seconds):
    """Preserve flight, initial transfer and touchdown. Only compress actual walking."""
    if not isinstance(gait, Sequence):
        return gait
    original = len(gait.loads)
    budget = (seconds - 0.6) / DT + 100
    if original <= budget:
        return gait
    new = Sequence()
    for i, (offset, g) in enumerate(gait.parts):
        end = gait.parts[i + 1][0] if i + 1 < len(gait.parts) else original
        if isinstance(g, np.ndarray):
            new.add(g, end - offset)
            continue
        last = len(g.loads) - 100
        if last <= 85 or np.min(g.posture[0][:, 0]) < 0.485:
            new.add(g, end - offset)
            continue
        # Never shorten launch preparation, which occupies the final two steps.
        launch = any(w is g for _, w, _ in gait.strips)
        k = last - (42 if launch else 0)
        if k <= 55:
            new.add(g, end - offset)
            continue
        # Delete time only from the interior of double support. Keep all swing samples.
        cut_at = np.where(np.diff(g.moving.any(1).astype(int)) == -1)[0] + 1
        remove = [i + 1 for i in cut_at if i + 3 < k and not g.moving[i + 2].any()]
        if not remove:
            new.add(g, end - offset)
            continue
        clock = np.delete(np.arange(len(g.loads)), remove)
        w = sample(g, clock)
        cut = len(g.loads) - len(clock)
        for due, part, strip in gait.strips:
            if part is g:
                new.strips.append((len(new.loads) + due - offset - cut, w, strip))
        new.add(w, end - offset - cut)
    return new


def return_path(start, yaw, boxes, floor, waypoints, angle=0.0):
    """For a there-and-back mission, keep both feet on the same free patches on return."""
    targets = np.array(waypoints)
    far = np.linalg.norm(targets - start, axis=1).argmax()
    if far != len(targets) - 2:
        return None
    g = traverse(start, targets[far], boxes, yaw, floor, angle)
    mid = g.feet[0][:, :, :2].mean(1)
    heading = g.posture[0][:, 2]
    center = mid - 0.11 * np.column_stack([np.cos(heading), np.sin(heading)])
    index = 0
    for pt in targets[: far + 1]:
        inside = np.flatnonzero(np.linalg.norm(center[index:] - pt, axis=1) < 0.38)
        if not len(inside):
            return None
        index += inside[0]
    if np.linalg.norm(center - targets[-1], axis=1).min() > 0.38:
        return None
    # Reverse the load sequence, including tall swing profiles, in continuous support.
    k = len(mid) - 85
    return sample(g, np.r_[np.arange(k), np.arange(k, 0, -1)])


def guarded_brake(m, q, v, ctrl, limits):
    """Preview the initial braking transient in the controller's robot model.
    Select the least disruptive contact-free correction before executing tick zero.
    """
    import mujoco as mj

    nominal = ctrl.brake
    obstacle = np.array([m.geom(i).name.startswith("obstacle_") for i in range(m.ngeom)])
    if not obstacle.any():
        return nominal
    d = mj.MjData(m)

    def trial(targets):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = q, v
        for i, u in enumerate(targets):
            for _ in range(4):
                d.ctrl[:] = np.clip(ctrl.kp * (u - d.qpos[7:]) - ctrl.kd * d.qvel[6:], -limits, limits)
                mj.mj_step(m, d)
                if d.ncon and obstacle[d.contact.geom].any():
                    j = int(d.contact.geom[obstacle[d.contact.geom].any(1)][0].max())
                    return i, m.body(m.geom_bodyid[j]).name
        return len(targets), ""

    _, link = trial(nominal)
    if not link:
        return nominal
    side = 1 if link.startswith("left") else -1
    from .skills import parameters

    # Precomputed on open floor for the two directions, independent of test geometry.
    guarded = np.asarray(parameters(f"side{side}"))
    for weight in [1.0, 0.88, 0.74, 0.6]:
        pulse = nominal + weight * (guarded - nominal)
        if trial(pulse)[0] == len(pulse):
            return pulse
    t = np.arange(len(nominal))
    roll = np.interp(t, [0, 7, 12, 19, 30], [1, 1, 0.53, 0.15, 0])
    guard = np.interp(t, [0, 6, 14, 24, 33], [0.7, 1, 1, 0.84, 0.45])
    j = 15 if side == 1 else 22
    arm = "ankle" not in link and "knee" not in link
    for pull in [0, 0.04, 0.08, 0.13] if arm else [0.05, 0.085, 0.145, 0.19]:
        for tuck in [0.15, 0.3, 0.48, 0.65] if arm else [0.0, 0.2, 0.4, 0.65]:
            u = nominal.copy()
            u[:, 1 if side == 1 else 7] -= side * pull * roll
            u[:, j + 1] -= side * tuck * guard
            u[:, j + 2] -= side * tuck * 0.57 * guard
            u[:, j] -= tuck * 0.22 * guard
            # Keep the wrist within the torso envelope.
            u[:, j + 3] -= tuck * 0.66 * guard
            if trial(u)[0] == len(u):
                return u
    return nominal


def goal_support(goal, start, boxes):
    """Sample landing locations near the requested point without moving the actual goal."""
    from g1nav.hl_rooms.route import Field

    solids = [b for b in boxes if b["z_bottom"] < 0.54 and b["z_top"] > 0.25]
    if not solids:
        return goal
    field = Field(solids)
    gap = field.query(goal[None])[0].min()
    if gap > 0.19:
        return goal
    th = np.arange(48) * (np.pi / 24)
    candidates = goal + np.concatenate(
        [r * np.column_stack((np.cos(th), np.sin(th))) for r in [0.12, 0.19, 0.235, 0.282]]
    )
    free = field.query(candidates)[0].min(1)
    distance = np.linalg.norm(candidates - start, axis=1)
    cost = 5.0 * np.maximum(0.34 - free, 0) + 0.18 * distance + np.linalg.norm(candidates - goal, axis=1)
    return candidates[np.argmin(cost)]


def progress(model, pd, q, gait, targets, budget, allow_steps=False):
    """Predict how many waypoints the candidate can reach safely.

    Simulates a candidate in planner-owned state with a nominal velocity and
    noise-free dynamics. Never reads the plant's hidden state, seed, or rewards.
    """
    from copy import deepcopy

    import mujoco as mj

    from g1nav.hl_nav.policy import Balance

    if isinstance(gait, Sequence):
        # The tracker aligns each landing to measured feet in place.
        gait = deepcopy(gait, {id(g): g for _, g in gait.parts if isinstance(g, np.ndarray)})

    d = mj.MjData(model)
    d.qpos[:] = q
    kp, kd, limit = (np.array(pd[k]) for k in ("kp", "kd", "effort_limit"))
    ctrl = Balance(model, kp, kd)
    ctrl.arms = np.zeros(2)
    ctrl.near = np.zeros(2)
    ctrl.guarded = 0
    wall = np.array([model.geom(i).name.startswith("obstacle_") for i in range(model.ngeom)])
    k = 0
    tick = 0
    for tick in range(min(len(gait.loads) - 1, int((budget - 0.3) / DT))):
        u = ctrl.control(d.qpos, d.qvel, gait, tick)
        for _ in range(4):
            d.ctrl[:] = np.clip(kp * (u - d.qpos[7:]) - kd * d.qvel[6:], -limit, limit)
            mj.mj_step(model, d)
            if (
                d.qpos[2] < 0.4
                or d.qpos[4] ** 2 + d.qpos[5] ** 2 > 0.147
                or (not allow_steps and d.ncon and wall[d.contact.geom].any())
            ):
                return k, tick
            if allow_steps and d.ncon and wall[d.contact.geom].any():
                for ct in d.contact:
                    a, b = ct.geom
                    if not (wall[a] or wall[b]):
                        continue
                    robot = b if wall[a] else a
                    if (
                        "ankle" not in model.body(model.geom_bodyid[robot]).name
                        or ct.pos[2] > 0.2
                        or abs(ct.frame[2]) < 0.72
                    ):
                        return k, tick
        if np.linalg.norm(d.qpos[:2] - targets[k]) < 0.38:
            k += 1
            if k == len(targets):
                return k, -tick
    return k, tick


def passage(model, pd, q, boxes, waypoints, deadline):
    """Select a continuous lane for an out-and-back passage."""
    from g1nav.loop import _yaw

    start = q[:2].astype(float)
    yaw = _yaw(q[3:7])
    floor = [b for b in boxes if b["z_top"] < 0.25]
    if len(floor) < 3 or max(max(b["half_xy"]) for b in floor) >= 0.38:
        return None
    best, choice = (-1, -1), None
    for angle in [0.0, 0.06, -0.06, 0.105, -0.105, 0.035, -0.035]:
        try:
            g = return_path(start, yaw, boxes, floor, waypoints, angle)
        except ValueError:
            continue
        if g is None:
            continue
        score = progress(model, pd, q, g, np.asarray(waypoints), deadline)
        if score > best:
            choice, best = g, score
        if best[0] == len(waypoints):
            break
    return choice


def retime_tour(seq, ratio):
    """Change the duration of walking legs without resampling a flight or launch."""
    if not isinstance(seq, Sequence):
        return sample(seq, np.linspace(0, len(seq.loads) - 1, int(len(seq.loads) * ratio)))
    result = Sequence()
    for j, (start, leg) in enumerate(seq.parts):
        stop = seq.parts[j + 1][0] if j + 1 < len(seq.parts) else len(seq.loads)
        if isinstance(leg, np.ndarray):
            result.add(leg, stop - start)
            continue
        strips = [(t, sensor) for t, part, sensor in seq.strips if part is leg]
        first = 45 if j == 0 or isinstance(seq.parts[j - 1][1], np.ndarray) else 25
        last = len(leg.loads) - (166 if strips else 100)
        if last <= first:
            result.add(leg, stop - start)
            continue
        count = int(np.ceil((last - first) * ratio))
        clock = np.r_[
            np.arange(first),
            np.linspace(first, last, count, endpoint=False),
            np.arange(last, len(leg.loads)),
        ]
        g = sample(leg, clock)
        earlier = len(leg.loads) - len(clock)
        for t, sensor in strips:
            result.strips.append((len(result.loads) + t - start - earlier, g, sensor))
        result.add(g, stop - start - earlier)
    return result


def deadline_walk(planner, q, yaw, boxes, targets, nominal, keep_route=False):
    """Use a dynamics forecast to choose among motions on time-critical routes."""
    from g1nav.motion.sprint import sprint

    targets = np.asarray(targets)
    span = len(nominal.loads) * DT - 2.0
    slack = planner.deadline - span
    if slack > 1.65 and planner.deadline >= 10:
        return nominal
    if not hasattr(nominal, "posture") and not isinstance(nominal, Sequence):
        return nominal

    def covers(g):
        count, _ = progress(planner.model, planner.pd, q, g, targets, planner.deadline)
        return count == len(targets)

    if slack > -0.9 and covers(nominal):
        return nominal
    start = q[:2].astype(float)
    ratio = np.clip((planner.deadline - 1.2) / (span + 0.2), 0.76, 0.971)
    if ratio > 0.835:
        for a in [ratio, max(ratio - 0.038, 0.817)]:
            candidate = retime_tour(nominal, a)
            if covers(candidate):
                return candidate
    # Keep mandatory gates and non-walkable rises on their original path.
    if keep_route or any(
        b["z_top"] < 0.25 and (b["z_top"] > 0.155 or min(b["half_xy"]) < 0.11) for b in boxes
    ):
        return nominal
    for duration, stride, height, lean in [
        (16, 0.225, 0.664, 0.44),
        (15, 0.25, 0.65, 0.33),
        (14, 0.268, 0.65, 0.31),
        (14, 0.256, 0.651, 0.30),
    ]:
        g = sprint(
            start,
            yaw,
            boxes,
            targets,
            duration=duration,
            stride=stride,
            level=height,
            lean=lean,
        )
        if g is not None and len(g.loads) * DT - 2.55 < planner.deadline and covers(g):
            return g
    return nominal


def interior_goal(planner, q, boxes, blocks, goal, gait):
    """Bias both footholds toward a goal inside the rubble, before reaching the far exit."""
    from g1nav.hl.gait import direction
    from g1nav.loop import _yaw
    from g1nav.motion.skills.rubble import axial_angle

    start = q[:2].astype(float)
    angle = axial_angle(boxes, goal - start)
    n = direction(angle)
    side = direction(angle + np.pi / 2)
    if n @ goal > max(n @ b["center_xy"] for b in blocks) + 0.4:
        return gait

    def plausible(g):
        mid = g.feet[0][:, :, :2].mean(1)
        pelvis = mid - 0.11 * direction(g.posture[0][:, 2])
        distance = np.linalg.norm(pelvis - goal, axis=1)
        return np.min(distance[: max(1, int((planner.deadline - 0.25) / DT))]) < 0.426

    def clears(g):
        return plausible(g) and progress(planner.model, planner.pd, q, g, [goal], planner.deadline)[0] == 1

    if clears(gait):
        return gait
    # Virtual no-step regions are used only in the lateral cost grid. The
    # vertical swing heights and forward simulation use the measured boxes.
    for spread in (0.264, 0.175, 0.31):
        exclude = [
            {
                "center_xy": goal + 0.11 * n + (spread + 0.58) * sign * side,
                "half_xy": [0.27, 0.58],
                "yaw": angle,
                "z_top": 0.35,
                "z_bottom": 0.0,
            }
            for sign in (-1, 1)
        ]
        for offset in (0.0, 0.07, -0.07):
            try:
                g = traverse(start, goal, boxes + exclude, _yaw(q[3:7]), blocks, offset)
            except ValueError:
                continue
            if clears(g):
                return g
    return gait
