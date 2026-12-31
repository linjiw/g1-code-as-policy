"""Convert a global cost route to foot poses, given only world-space geometry."""

from math import ceil, pi
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from g1nav.route import PLAY_ROUTE, CostRoute

from .gait import Gait, direction, reference, smooth


class Style(NamedTuple):
    height: float
    pitch: float
    waist: float
    stride: float
    stance: float
    lift: float
    ticks: int


def arc_length(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def curve(path, lengths, spacing=0.02, sigma=12):
    """Resample a polyline uniformly, preserving its endpoints while rounding corners."""
    s = np.linspace(0, lengths[-1], max(5, ceil(lengths[-1] / spacing) + 1))
    points = np.stack([np.interp(s, lengths, v) for v in path.T], axis=1)
    filtered = gaussian_filter1d(points, sigma, axis=0, mode="nearest")
    alpha = np.minimum(1.0, np.minimum(s, s[-1] - s) / 0.35)
    points += alpha[:, None] * (filtered - points)
    return points


def stairs(points, boxes):
    """Find crossings of raised strips. Return their center, forward normal, half depth and height."""
    for b in boxes:
        if not (0 < b["z_top"] <= 0.19 and max(b["half_xy"]) > 0.4):
            continue
        angle = b["yaw"]
        half = min(b["half_xy"])
        if b["half_xy"][1] == half:
            angle += pi / 2
        normal = direction(angle)
        delta = points - b["center_xy"]
        d = delta @ normal
        for idx in np.where(np.signbit(d[1:]) != np.signbit(d[:-1]))[0]:
            if np.linalg.norm(delta[idx]) > max(b["half_xy"]):
                continue
            sign = np.sign(d[idx + 1] - d[idx])
            center = points[idx] - normal * d[idx]
            yield idx, center, normal * sign, half, b["z_top"]


def projected(b, yaw):
    return abs(direction(yaw - b["yaw"])) @ b["half_xy"]


def foot_lanes(route, boxes, blocks):
    # Search for two continuous foot tracks straddling low rubble.
    # Include corridor walls in the clearance calculation.
    forward = route.goal - route.start
    base = np.arctan2(forward[1], forward[0])
    centers = np.array([b["center_xy"] for b in blocks])
    best = None
    for a in np.arange(base - 0.21, base + 0.211, 0.005):
        t, n = direction(a), direction(a + pi / 2)
        lo, hi = min(centers @ t) - 0.43, max(centers @ t) + 0.43
        bounds = []
        for b in boxes:
            x = t @ b["center_xy"]
            r = projected(b, a)
            if x + r < lo or x - r > hi:
                continue
            y = n @ b["center_xy"]
            r = projected(b, a + pi / 2)
            bounds.append((y, r + (0.19 if b["z_top"] > 0.19 else 0)))
        mid = n @ ((route.start + route.goal) * 0.5)
        y = mid + np.arange(-0.48, 0.481, 0.005)
        offsets, radii = np.array(bounds).T
        clear = (np.abs(y[:, None] - offsets) - radii).min(axis=1)
        valid = np.where(clear > 0.030)[0]
        for j in valid:
            # Between 16.5 and 47 cm apart on the 5 mm lateral grid.
            k = valid[(valid - j >= 33) & (valid - j <= 94)]
            if not len(k):
                continue
            width = (y[k] - y[j]) / 2
            score = (
                np.minimum(clear[k], clear[j])
                + 0.1 * (clear[j] + clear[k])
                - 0.13 * width
                - 0.04 * abs((y[j] + y[k]) / 2 - mid)
            )
            z = score.argmax()
            if best is None or score[z] > best[0]:
                best = score[z], a, lo, hi, (y[j] + y[k[z]]) / 2, width[z]
    return best


def door_segment(route, boxes):
    # Find the nearest jamb point opposite a thin upright leaf. The local line
    # through the opening is parallel to the leaf, halfway to that point.
    for leaf in boxes:
        size = leaf["half_xy"]
        if leaf["z_top"] < 1.5 or leaf["z_bottom"] > 0.02 or min(size) > 0.035 or max(size) < 0.25:
            continue
        a = leaf["yaw"] + (pi / 2 if size[1] > size[0] else 0.0)
        tangent = direction(a)
        if tangent @ (route.goal - route.start) < 0:
            tangent = -tangent
        origin = np.array(leaf["center_xy"])
        candidates = []
        for b in boxes:
            if b["z_top"] < 1.5 or b is leaf:
                continue
            axes = direction(b["yaw"] + np.array([0, pi / 2]))
            normal = axes[np.argmin(b["half_xy"])]
            if normal @ (route.goal - route.start) < 0:
                normal = -normal
            if not (0.2 < normal @ tangent < 0.95):
                continue
            for corner in (
                np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * b["half_xy"] @ axes + b["center_xy"]
            ):
                along = (corner - origin) @ tangent
                if abs(along) > max(size):
                    continue
                at = origin + along * tangent
                gap = np.linalg.norm(corner - at) - min(size)
                if gap > 0.34 and gap < 0.8:
                    mid = corner + (at - corner) * 0.5 * gap / (gap + min(size))
                    if np.min(np.linalg.norm(route.path - mid, axis=1)) < 0.55:
                        candidates.append((gap, mid, tangent, normal))
        if candidates:
            return min(candidates, key=lambda x: x[0])


def through_gap(route, door):
    _, mid, tangent, normal = door
    shift = (route.path - mid) @ normal
    leg = min(0.42, 0.31 / (1 - (tangent @ normal) ** 2) ** 0.5)
    a, b = mid - leg * tangent, mid + leg * tangent
    path = np.vstack(
        [route.path[shift < -0.98], a - 0.36 * normal, a, b, b + 0.36 * normal, route.path[shift > 0.98]]
    )
    path[0], path[-1] = route.start, route.goal
    return curve(path, arc_length(path), spacing=0.015, sigma=10)


def offset_path(points, boxes):
    # Smooth a geometric correction near corners and goals beside raised ground.
    # Keep the path on the approach side if it does not cross the step.
    out = points.copy()
    pushes = np.zeros_like(points)
    for b in boxes:
        axes = direction(b["yaw"] + np.array([0, pi / 2]))
        delta = (points - b["center_xy"]) @ axes.T
        size = np.array(b["half_xy"])
        if b["z_top"] <= 0.19:
            j = size.argmin()
            if size.max() > 0.4 and (delta[:, j] * delta[0, j] > 0).all():
                d = np.maximum(size[j] + 0.195 - abs(delta[:, j]), 0)
                d *= np.clip((size[1 - j] + 0.5 - abs(delta[:, 1 - j])) / 0.3, 0, 1)
                out += np.outer(d * np.sign(delta[0, j]), axes[j])
        elif b["z_bottom"] < 0.5:
            toward = delta - np.clip(delta, -size, size)
            dist = np.linalg.norm(toward, axis=1)
            pushes += (toward @ axes) * (np.maximum(0.38 - dist, 0) / np.maximum(dist, 0.01))[:, None]
    out += gaussian_filter1d(pushes, 9, axis=0)
    return out


def clearance(points, boxes):
    low = 2.0
    for b in boxes:
        if not (0.60 < b["z_bottom"] < low):
            continue
        axes = direction(b["yaw"] + np.array([0, pi / 2]))
        d = np.abs((points - b["center_xy"]) @ axes.T) - b["half_xy"]
        if (d.max(axis=1) < 0.13).any():
            low = b["z_bottom"]
    return low


def terrain_path(route, boxes):
    """Prefer a clear detour. If rubble spans the corridor, look for parallel gaps."""
    blocks = [b for b in boxes if b["z_top"] <= 0.19 and max(b["half_xy"]) <= 0.4]
    lane = None
    if blocks:
        aim = route.goal.copy()
        for b in blocks:
            basis = direction(b["yaw"] + np.array([0, pi / 2]))
            local = basis @ (aim - b["center_xy"])
            inside = b["half_xy"] - abs(local)
            if inside.min() > -0.07:
                j = inside.argmin()
                aim += basis[j] * np.sign(local[j]) * (inside[j] + 0.09)
        detour = CostRoute(
            route.start,
            aim,
            [b for b in boxes if b["z_top"] > 0.19 or b in blocks],
            step_over_m=0.01,
            **PLAY_ROUTE,
        )
        if detour.hard_used and detour.hard_used >= 0.2:
            route = detour
        elif len(blocks) > 1:
            lane = foot_lanes(route, boxes, blocks)
    points = curve(route.path, route.arc)
    if route.hard_used and route.hard_used >= 0.2:
        points = offset_path(points, boxes)
    if lane:
        _, angle, lo, hi, mid, _ = lane
        n = direction(angle + pi / 2)
        x = points @ direction(angle)
        weight = np.clip(1 - np.maximum(lo - x, x - hi) / 1.8, 0, 1)
        points += np.outer(weight * (mid - points @ n), n)
    door = door_segment(route, boxes)
    if door:
        points = through_gap(route, door)
    return points, lane, door


def choose_style(low, door, lane, rises):
    """Whole-body posture and stride selected from available vertical and lateral space."""
    style = Style(0.647 if rises else 0.682, 0.50, 0.46, 0.18 if lane else 0.201, 0.095, 0.042, 18)
    if low < 1.055:
        style = Style(0.65, 0.66, 0.49, 0.18, 0.105, 0.035, 19)
    if low < 0.945:
        style = Style(0.57, 0.69, 0.49, 0.16, 0.11, 0.036, 18)
    if low < 0.85:
        style = Style(0.493, 0.72, 0.51, 0.121, 0.113, 0.028, 18)
    if low < 0.745:
        style = Style(0.418, 0.752, 0.512, 0.092, 0.115, 0.021, 16)
    if door:
        style = Style(0.705, 0.11, 0.10, 0.158, 0.078, 0.037, 20)
    return style


def footsteps(points, origin, yaw, style, rises, lane):
    """Place alternating soles along the path and on both sides of each elevation change."""
    arc = arc_length(points)
    steps = []

    def add(xy, angle, z=0.0, slow=False):
        i = len(steps)
        spread = style.stance
        dur, ds = (32, 10) if slow else (style.ticks, 4)
        if rises and not slow:
            dur, ds = 17, 3
        if lane:
            _, angle_lane, lo, hi, _, width = lane
            x = xy @ direction(angle_lane)
            spread += (width - spread) * np.clip(1 - max(lo - x, x - hi) / 0.8, 0, 1)
            if spread > 0.105:
                dur, ds = 22, 6
        foot = xy + (-1) ** i * spread * direction(angle + pi / 2)
        steps.append((np.r_[foot, z, angle], dur, ds, style.lift))

    def flat(start, end, a, entry, endpoint, target_angle=None):
        # Round corners while limiting per-step heading changes.
        where = (arc > start + 0.02) & (arc < end - 0.02)
        seg = np.vstack([entry, points[where], endpoint])
        s = arc_length(seg)
        if s[-1] < 0.01:
            return a
        delta = np.diff(seg, axis=0)
        theta = np.unwrap(np.r_[a, np.arctan2(delta[:, 1], delta[:, 0])])[1:]
        theta = np.r_[theta, theta[-1]]
        if target_angle is not None:
            theta += np.clip(1 - (s[-1] - s) / 0.65, 0, 1) * ((target_angle - theta + pi) % (2 * pi) - pi)
        while abs(theta[0] - a) > 0.18:
            a += np.clip(theta[0] - a, -0.21, 0.21)
            add(entry, a)
        x = 0.0
        while x < s[-1] - 0.001:
            rem = s[-1] - x
            ds = rem / ceil(rem / style.stride)
            while abs(np.interp(x + ds, s, theta) - a) > 0.235 and ds > 0.07:
                ds *= 0.87
            x += ds
            a += np.clip(np.interp(x, s, theta) - a, -0.245, 0.245)
            add(np.array([np.interp(x, s, v) for v in seg.T]), a)
        return a

    a = yaw
    start = 0.0
    entry = origin
    for idx, center, n, half, h in rises:
        mid = arc[idx]
        angle = np.arctan2(n[1], n[0])
        dist = half + 0.12
        left = mid - dist - 0.16
        right = mid + dist + 0.16
        # Align the last approach and first departure perpendicular to the riser.
        for sign, loc in [(-1, left), (1, right)]:
            r = (arc - loc) * sign
            mask = (r >= 0) & (r < 0.70)
            points[mask] += (center + sign * (dist + 0.16) * n - points[np.argmin(abs(arc - loc))]) * (
                1 - r[mask, None] / 0.7
            )
        a = flat(start, left, a, entry, center - (dist + 0.16) * n, angle)
        a += (angle - a + pi) % (2 * pi) - pi
        add(center - dist * n, a, slow=True)
        count = max(2, ceil((half - 0.12) * 2 / 0.16) + 1)
        for off in np.linspace(-half + 0.12, half - 0.12, count):
            add(center + off * n, a, h, True)
        add(center + dist * n, a, slow=True)
        entry = center + (dist + 0.16) * n
        add(entry, a, slow=True)
        start = right
    a = flat(start, arc[-1], a, entry, points[-1])
    add(points[-1], a)
    return steps


def plan_gait(route, yaw, boxes):
    """Plan a whole walk from the static rectangles, current pose and route to the goal."""
    points, lane, door = terrain_path(route, boxes)
    rises = sorted(stairs(points, boxes), key=lambda r: r[0])
    low = clearance(points, boxes)
    style = choose_style(low, door, lane, rises)
    steps = footsteps(points, route.start, yaw, style, rises, lane)
    g = Gait(route.start, yaw, steps, style.height, style.pitch, style.waist)
    g.compact = door is not None
    if low < 0.85:
        # Turn before entering the deepest squat. The hip has more range here.
        q = g.posture[0]
        t = np.arange(len(q))
        q[:, [0, 1, 3]] += (smooth((t - 9) / 38) * (1 - smooth((t - 104) / 84)))[:, None] * np.array(
            [0.56 - style.height, 0.60 - style.pitch, 0.45 - style.waist]
        )
        g.posture = reference(q)
    if door and low < 1.26:
        _, mid, _, normal = door
        q = g.posture[0]
        k = np.argmax((g.feet[0][:, :, :2].mean(1) - mid) @ normal > 0.45)
        q[:, [0, 1, 3]] += smooth((np.arange(len(q)) - k) / 46)[:, None] * np.array([-0.035, 0.416, 0.37])
        g.posture = reference(q)
    return g
