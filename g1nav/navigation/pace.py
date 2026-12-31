"""Turn a collision-aware route into time-stamped alternating support phases."""

from functools import cached_property

import numpy as np

from g1nav.hl.gait import DT, Gait, direction
from g1nav.hl.path import arc_length, curve
from g1nav.hl_rooms.route import Field
from g1nav.route import PLAY_ROUTE, CostRoute


class Route:
    """Materialize the fallback route only if the clearance grid fails."""

    def __init__(self, start, goal, boxes):
        self.start, self.goal, self.boxes = start, goal, boxes

    @cached_property
    def fallback(self):
        return CostRoute(self.start, self.goal, self.boxes, **PLAY_ROUTE)

    @property
    def path(self):
        return self.fallback.path

    @property
    def arc(self):
        return self.fallback.arc

    @property
    def hard_used(self):
        return self.fallback.hard_used


def cruise(line, yaw, speed, urgent=False):
    """Control speed via both stride and cadence. Preserve swing time in bends."""
    arc = arc_length(line)
    length = arc[-1]
    angle = yaw
    steps = []
    width = 0.082 if not urgent else 0.067

    def point(s):
        return np.array([np.interp(s, arc, col) for col in line.T])

    def step(x, ticks, support=3):
        sole = point(x) + (-1) ** len(steps) * width * direction(angle + np.pi / 2)
        steps.append((np.r_[sole, 0.0, angle], ticks, support, 0.025 if urgent else 0.039))

    x = 0.0
    while length - x > 0.001:
        dx, dy = point(x + 0.36) - point(x - 0.12)
        bend = (np.arctan2(dy, dx) - angle + np.pi) % (2 * np.pi) - np.pi
        if abs(bend) > (0.37 if urgent else 0.34):
            angle += np.sign(bend) * 0.212
            step(x, 16)
            continue
        angle += np.clip(bend, -0.232, 0.232)
        limit = 1.16 - 0.95 * abs(bend) if urgent else 0.90 - 1.85 * abs(bend)
        local = min(speed, max(0.39, limit))
        ticks = int(np.clip(round(22 - local * 9), 14 if urgent else 16, 19))
        stride = min(
            (0.198 + 0.054 * len(steps)) if urgent else (0.175 + 0.038 * len(steps)),
            local * DT * ticks,
            0.326 if urgent else 0.25 - 0.28 * abs(bend),
        )
        # Split the remainder to avoid a tiny last step at full cadence.
        remaining = length - x
        x += remaining / np.ceil(remaining / stride) if remaining < 2.2 * stride else stride
        step(x, ticks, 1 if urgent and ticks <= 15 else 2 if ticks <= 16 else 3)
    step(length, 17)
    g = Gait(line[0], yaw, steps, 0.662, 0.23 if urgent else 0.355, 0.21 if urgent else 0.32)
    g.compact = True
    return g


def fast_path(route, yaw, speed, deadline):
    """Reserve the specialist gaits for narrow gaps, steep turns and overheads."""
    start, goal, boxes = route.start, route.goal, route.boxes
    if np.linalg.norm(goal - start) < 0.75:
        return None
    line = np.array([start, goal])
    if boxes:
        field = Field(boxes)
        if field.solid.any():
            if field.query(np.array([start, goal]))[0][:, field.solid].min() < 0.31:
                return None
            line = field.path(start, goal, route)
        else:
            line = curve(line, arc_length(line))
        if len(line) < 3:
            return None
        dist = field.query(line)[0].min(0)
        if (dist[field.solid] < 0.30).any() or (dist[(~field.solid) & (field.bottom < 1.30)] < 0.38).any():
            return None
        if dist[field.solid].min(initial=1) < 0.37:
            speed = min(speed, 0.71)
        if (
            dist[field.solid].min(initial=1) < 0.42
            or (dist[(~field.solid) & (field.bottom < 1.43)] < 0.46).any()
        ):
            speed = min(speed, 0.88)
    if speed > 0.95:
        # Keep double support through tight corners and large entry rotations.
        delta = np.diff(line, axis=0)
        angles = np.unwrap(np.r_[yaw, np.arctan2(delta[:, 1], delta[:, 0])])
        if abs(angles[1] - yaw) > 0.55 or np.ptp(angles[1:]) > 0.85:
            speed = 0.89
    speed = max(speed, min(0.91, arc_length(line)[-1] / max(1.0, deadline - 4)))
    return cruise(line, yaw, min(speed, 1.10), urgent=speed > 0.95)


def bypass(start, yaw, goal, box):
    """Pass the closer free end of an isolated low barrier on a smooth arc."""
    center = np.asarray(box["center_xy"])
    normal = direction(box["yaw"] + (np.pi / 2 if box["half_xy"][0] > box["half_xy"][1] else 0))
    side = np.array([-normal[1], normal[0]])

    def route(sign):
        mid = center + sign * (max(box["half_xy"]) + 0.40) * side
        line = np.array([start, mid, goal])
        s = arc_length(line)
        angle = np.arctan2(*(mid - start)[::-1])
        return s[-1] + abs((angle - yaw + np.pi) % (2 * np.pi) - np.pi), curve(
            line, s, spacing=0.025, sigma=19
        )

    line = min(map(route, (-1, 1)), key=lambda r: r[0])[1]
    g = cruise(line, yaw, 1.16, urgent=True)
    # Start transferring load as soon as the initial brake ends. Compress
    # the crouch transition without dropping any swings or changing the clock.
    from g1nav.hl.gait import reference

    cut = 32
    for key in ("loads", "zmp", "dcm", "omega", "moving"):
        setattr(g, key, getattr(g, key)[cut:])
    g.feet = reference(g.feet[0][cut:])
    pose = g.posture[0]
    p = pose[cut:].copy()
    for j in (0, 1, 3):
        p[: 55 - cut, j] = np.interp(np.linspace(0, 55, 55 - cut), np.arange(56), pose[:56, j])
    g.posture = reference(p)
    return g


def phases(g):
    swing = g.moving.any(1).astype(int)
    begin = np.flatnonzero(np.diff(swing, prepend=0) == 1)
    end = np.flatnonzero(np.diff(swing, prepend=0) == -1)
    ticks = np.diff(np.r_[begin, len(swing) - 100])
    support = ticks - (end - begin)
    return begin, end, ticks, support


def cadence(g, speed, deadline):
    """Retain the original footholds near obstacles, change time between contacts.

    Advance each swing on its own clock. Restore the old clock in a deep squat,
    while twisting sideways, and on the first and last steps. Rebuild the
    pressure preview on the new time base before the balance loop sees it.
    """
    height = 9.81 / g.omega[-1] ** 2 + 0.065
    if height < 0.55 or hasattr(g, "twist") or height > 0.70:
        return g
    begin, end, ticks, support = phases(g)
    if len(begin) < 5:
        return g
    travel = np.linalg.norm(np.diff(g.feet[0][end, :, :2].mean(1), axis=0), axis=1)
    turning = np.abs(np.diff(g.posture[0][end, 2])) > 0.13
    minimum = 16 if height > 0.66 else 17
    target = np.rint(travel / (DT * speed)).astype(int)
    new = ticks.copy()
    new[1:] = np.where(turning, ticks[1:], np.maximum(minimum, np.minimum(target, ticks[1:] + 1)))
    new = np.clip(new, ticks - 3, ticks + 1)
    new[:2], new[-2:] = ticks[:2], ticks[-2:]
    if np.sum(new) + 95 > deadline / DT:
        new = np.minimum(new, ticks)
    return retime(g, begin, end, ticks, support, new)


def recover_time(g):
    """Reduce step periods on late approaches without changing the foot targets."""
    begin, end, ticks, support = phases(g)
    if len(begin) < 12:
        return g
    # Keep entry, stopping and the most rapid crouch steps unchanged.
    new = ticks.copy()
    new[3:-3] -= ticks[3:-3] >= 15
    return retime(g, begin, end, ticks, support, new)


def retime(g, begin, end, ticks, support, new):
    from scipy.signal import lfilter

    from g1nav.hl.gait import reference

    if np.array_equal(new, ticks):
        return g
    new_begin = begin[0] + np.r_[0, np.cumsum(new[:-1])]
    new_end = new_begin + new - np.where(new < ticks, np.minimum(support, 3), support)
    # Interpolate swing and transfer separately. The support foot stays planted.
    src = np.column_stack((begin, end)).ravel()
    dst = np.column_stack((new_begin, new_end)).ravel()
    n = len(g.loads) + new.sum() - ticks.sum()
    times = np.interp(np.arange(n), np.r_[0, dst, n], np.r_[0, src, len(g.loads)])
    lo = times.astype(int)
    hi = np.minimum(lo + 1, len(g.loads) - 1)

    def sample(a):
        w = (times - lo).reshape((-1,) + (1,) * (a.ndim - 1))
        return a[lo] + w * (a[hi] - a[lo])

    g.posture = reference(sample(g.posture[0]))
    g.feet = reference(sample(g.feet[0]))
    g.loads = sample(g.loads)
    if hasattr(g, "twist"):
        g.twist = sample(g.twist)
    g.omega = sample(g.omega)
    g.moving = g.moving[lo]
    g.zmp = (g.feet[0][:, :, :3] * g.loads[:, :, None]).sum(axis=1)
    g.dcm = g.zmp[:, :2].copy()
    decay = np.exp(-DT * g.omega)
    # Once the initial posture transition ends, this is a constant-pole filter.
    a = decay[-1]
    g.dcm[55:] = lfilter([1 - a], [1, -a], g.dcm[55:][::-1], axis=0, zi=a * g.dcm[-1:])[0][::-1]
    for i in range(54, -1, -1):
        g.dcm[i] += decay[i] * (g.dcm[i + 1] - g.dcm[i])
    return g
