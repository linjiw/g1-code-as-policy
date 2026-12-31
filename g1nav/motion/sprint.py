"""Continuous motion for long tours over narrow platforms."""

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from g1nav.hl.gait import Gait, direction
from g1nav.hl_rooms.route import Field, arc_length


def sprint(
    start,
    yaw,
    boxes,
    waypoints,
    stride=0.268,
    duration=14,
    width=0.082,
    rate=0.285,
    rise=22,
    level=0.65,
    lean=0.31,
    offset=0.035,
    brake=0.307,
    adaptive=False,
    pad_shift=0.0,
):
    # Evaluate a there-and-back route as two smooth curves. Moving through
    # points on the outgoing curve avoids repeated stopping and turning.
    targets = np.array(waypoints)
    tall = [b for b in boxes if b["z_top"] > 0.25]
    floor = [b for b in boxes if b["z_top"] <= 0.25]
    if adaptive:
        # Keep isolated low clutter in the avoidance field. A full-width
        # sill may instead support a flat sole.
        floor = [b for b in floor if max(b["half_xy"]) > 0.31 and b["z_top"] <= 0.17]
        tall = [b for b in boxes if b not in floor]
    field = Field(tall) if tall else None
    low = Field(floor) if floor else None

    def lane(first, last):
        if field is None or not np.any(field.solid):
            return np.linspace(first, last, max(2, int(np.linalg.norm(first - last) / 0.02)))
        return field.path(first, last, SimpleNamespace(path=np.array([first, last])))

    paths = []
    cursor = start
    index = 0
    if adaptive:
        # Smooth waypoints that do not require reversing. In particular a
        # waypoint on top of a sill should not cause a stop on the edge.
        path = None
        for j, goal in enumerate(targets):
            segment = lane(cursor, goal)
            path = segment if path is None else np.vstack([path, segment[1:]])
            if j + 1 < len(targets):
                a = goal - cursor
                b = targets[j + 1] - goal
                turn = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-7)
            if j + 1 == len(targets) or turn < -0.56:
                paths.append(path)
                path = None
            cursor = goal
        index = len(targets)
    while index < len(targets):
        # Join consecutive legs if the shortest lane already passes the
        # intervening targets in order. Preserve deliberate reversals.
        for endpoint in range(len(targets) - 1, index - 1, -1):
            if np.linalg.norm(cursor - targets[endpoint]) < 0.4 and endpoint > index:
                continue
            path = lane(cursor, targets[endpoint])
            offset_index = 0
            for target in targets[index:endpoint]:
                hit = np.flatnonzero(np.linalg.norm(path[offset_index:] - target, axis=1) < 0.325)
                if not len(hit):
                    break
                offset_index += hit[0]
            else:
                if field is not None:
                    distances = field.query(path)[0]
                    if distances[:, field.solid].min(initial=10.0) < 0.195:
                        return None
                paths.append(path)
                cursor = targets[endpoint]
                index = endpoint + 1
                break
        else:
            return None
    steps = []
    theta = yaw

    def add(pt, d=duration, z=0, ds=1):
        sole = pt + (-1) ** len(steps) * width * direction(theta + np.pi / 2)
        steps.append((np.r_[sole, z, theta], d, ds, 0.044))

    for j, path in enumerate(paths):
        path = gaussian_filter1d(path, 5, axis=0, mode="nearest")
        s = arc_length(path)
        gap = low.query(path)[0] if low is not None else np.empty((len(path), 0))
        active = np.flatnonzero(gap.min(axis=0) < 0.02)
        if adaptive and len(active):
            from g1nav.hl.gait import smooth

            # Straighten each crossing before timing it. A diagonal approach
            # leaves a toe at the vertical face while the other foot is up.
            for block in active:
                b = floor[block]
                normal = direction(b["yaw"] + np.argmin(b["half_xy"]) * np.pi / 2)
                signed = (path - b["center_xy"]) @ normal
                k = np.flatnonzero(gap[:, block] < 0.01)
                if not len(k):
                    continue
                k = (k[0] + k[-1]) // 2
                sign = 1 if signed[-1] > signed[0] else -1
                d = s - s[k]
                line = path[k] + np.outer(sign * d - signed[k], normal)
                mask = smooth((1.04 - abs(d)) / 0.52) * smooth(np.minimum(s, s[-1] - s) / 0.38)
                path += mask[:, None] * (line - path)
            s = arc_length(path)
            gap = low.query(path)[0]
        aims = []
        for block in active:
            ids = np.flatnonzero(gap[:, block] < 0.001)
            if not len(ids) or not 0.21 < s[ids[-1]] - s[ids[0]] < (0.76 if adaptive else 0.43):
                return None
            mid = (s[ids[0]] + s[ids[-1]]) / 2
            aims.append((mid, low.top[block], 0.5 * (s[ids[-1]] - s[ids[0]])))
        aims.sort()
        x = 0.0

        def at(t, s=s, path=path):
            return np.array([np.interp(t, s, col) for col in path.T])

        def angle(t, heading):
            delta = at(t + 0.43) - at(t - 0.25)
            return (np.arctan2(delta[1], delta[0]) - heading + np.pi) % (2 * np.pi) - np.pi

        if j:
            while abs(angle(x, theta)) > rate * 1.1:
                theta += rate * np.sign(angle(x, theta))
                add(at(x), 14, 0.0, 3)
        before = len(steps)

        def walk(end, before=before):
            nonlocal x, theta
            while end - x > 0.01:
                turn = angle(x + 0.115, theta)
                theta += np.clip(turn, -rate, rate)
                ds = min(0.184 + (len(steps) - before) * 0.045, stride)
                ds *= np.clip(1.06 - 0.6 * abs(turn), 0.47, 1)
                if end - x < 1.4 * ds:
                    ds = end - x if end - x <= ds * 1.03 else 0.5 * (end - x)
                x += ds
                add(at(x))

        for mid, h, half in aims:
            if adaptive:
                brake = max(0.298, half + 0.164 + pad_shift)
                offset = min(0.146, max(0.01, half - 0.122))
            if x > mid - brake - 0.16 or mid + brake + 0.155 > s[-1]:
                return None
            walk(mid - brake - 0.16)
            add(at(mid - brake), rise, 0.0, 5)
            theta += np.clip(angle(mid, theta), -rate, rate)
            if adaptive and half > 0.2:
                pad = half - 0.107 + pad_shift * 0.3
                add(at(mid - pad), rise, h, 6)
                add(at(mid - 0.043), rise, h, 5)
                add(at(mid + 0.046), rise, h, 5)
                add(at(mid + pad), rise, h, 6)
            else:
                add(at(mid - offset), rise, h, 5)
                add(at(mid + offset), rise, h, 5)
            x = mid + brake
            add(at(x), rise, 0.0, 6)
            x += 0.155
            add(at(x), rise, 0.0, 6)
        walk(s[-1])
        add(path[-1], 16, 0.0, 3)
    g = Gait(start, yaw, steps, level, lean, lean * 0.91)
    g.compact = True
    if adaptive:
        from g1nav.hl.gait import reference, smooth

        # Treat a raised foot as a transient swing, not as a load-bearing
        # step, until it has cleared the front edge.
        f = g.feet[0]
        for foot in (0, 1):
            on = g.moving[:, foot]
            for a, b in zip(
                np.flatnonzero(np.diff(on.astype(int), prepend=0) > 0),
                np.flatnonzero(np.diff(on.astype(int), append=0) < 0) + 1,
            ):
                delta = f[b, foot, 2] - f[a, foot, 2]
                if abs(delta) < 0.04:
                    continue
                u = np.arange(b - a) / (b - a)
                up = delta > 0
                f[a:b, foot, 2] += 0.027 * (4 * u * (1 - u)) ** 2
                s = smooth((u - 0.21) / 0.79) if up else smooth(u / 0.77)
                f[a:b, foot, :2] = f[a, foot, :2] + s[:, None] * (f[b, foot, :2] - f[a, foot, :2])
        g.feet = reference(f)
        # Anticipate overheads with the torso before lifting the foot.
        roof = [b for b in boxes if 0.63 < b["z_bottom"] < 1.35]
        if roof:
            overhead = Field(roof)
            xy = g.feet[0][:, :, :2].mean(1)
            gap = overhead.query(xy)[0]
            floor_lift = g.feet[0][:, :, 2].max(1)
            near = smooth((1.05 - gap) / 0.69)
            strength = smooth((1.26 - overhead.bottom[None, :] + floor_lift[:, None]) / 0.27)
            w = gaussian_filter1d((near * strength).max(1), 7)
            p = g.posture[0]
            p[:, [0, 1, 3]] += w[:, None] * np.array([0.627 - level, 0.592 - lean, 0.446 - lean * 0.91])
            g.posture = reference(p)
    return g


def expedite(start, yaw, boxes, targets, deadline, normal):
    """Use a load-bearing step only for time-critical multigoal traversals.

    This motion can exert appreciable force on the top surface. Keep jump
    motions for crossings that must avoid all obstacle contact.
    """
    if len(normal.loads) * 0.02 - 2.0 < deadline + 2.0:
        return normal
    strips = [b for b in boxes if b["z_top"] <= 0.25]
    if not strips or len(strips) == len(boxes):
        return normal
    if not all(0.11 <= min(b["half_xy"]) <= 0.19 and b["z_top"] <= 0.155 for b in strips):
        return normal
    if any(0.55 < b["z_bottom"] < 1.1 for b in boxes):
        return normal
    candidate = sprint(start, yaw, boxes, targets)
    if candidate is not None and len(candidate.loads) < len(normal.loads):
        return candidate
    return normal
