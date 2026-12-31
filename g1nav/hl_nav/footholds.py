"""Find two continuous foot tracks through a corridor of low blocks."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from g1nav.hl.gait import Gait, direction
from g1nav.hl.path import projected


def tracks(start, yaw, goal, boxes, shin=False, extend=False, fast=False):
    rubble = [b for b in boxes if b["z_top"] < 0.25]
    walls = [b for b in boxes if b["z_bottom"] < 0.5 and b["z_top"] > 1.6]
    if (
        len(rubble) < 3
        or len(walls) + len(rubble) != len(boxes)
        or max(max(b["half_xy"]) for b in rubble) > 0.38
    ):
        return None
    delta = goal - start
    # Require two parallel enclosing walls in the direction of travel.
    if np.linalg.norm(delta) < 2.0 or len(walls) < 2:
        return None
    angle = np.arctan2(delta[1], delta[0])
    headings = np.array([b["yaw"] + (np.pi / 2 if b["half_xy"][1] > b["half_xy"][0] else 0) for b in walls])
    offsets = (headings - angle + np.pi / 2) % np.pi - np.pi / 2
    if np.sum(np.abs(offsets) < 0.17) < 0.6 * len(walls):
        return None
    angle += np.median(offsets[np.abs(offsets) < 0.17])
    along, side = direction(angle), direction(angle + np.pi / 2)
    ox = (start + goal) @ side / 2
    bounds = [
        (
            along @ b["center_xy"],
            side @ b["center_xy"] - ox,
            projected(b, angle),
            projected(b, angle + np.pi / 2),
        )
        for b in rubble
    ]
    left = min(x - w for x, _, w, _ in bounds) - 0.4
    right = max(x + w for x, _, w, _ in bounds) + 0.4
    # Goals amidst blocks can be reached while following the tracks to
    # a safe support point beyond the block field.
    if extend and left - 0.1 <= goal @ along < right + 0.36:
        fast = True
        goal = goal + along * (right + 0.4 - goal @ along)
    if left <= start @ along + 0.42 or right >= goal @ along - 0.35:
        return None
    width = min(
        abs(side @ b["center_xy"] - ox) - projected(b, angle + np.pi / 2)
        for b, a in zip(walls, offsets)
        if abs(a) < 0.17
    )
    if width < 0.37:
        return None

    # State = lateral center, half stance. Optimize the bottleneck clearance
    # of two moving, finite-size feet while penalizing abrupt changes in stance.
    x = np.linspace(left, right, int(np.ceil((right - left) / 0.071)) + 1)
    stance = np.arange(0.0575, 0.2725, 0.01) if shin else np.arange(0.06, 0.241, 0.01)
    y, h = np.meshgrid(np.arange(-0.51, 0.511, 0.01), stance, indexing="ij")
    desired, minimum, spread_penalty, drift_penalty = (
        (0.09, 0.067, 0.21, 0.58) if shin else (0.093, 0.058, 0.6, 0.26)
    )
    gid = np.arange(y.size).reshape(y.shape)
    prev, penalty = [], []
    for dy in range(-2, 3):
        for dh in range(-2, 3):
            if abs(dy) + abs(dh) > 2:
                continue
            ids = np.roll(gid, (dy, dh), axis=(0, 1))
            prev.append(ids.ravel())
            distance = ((y - y.ravel()[ids]) ** 2 + (h - h.ravel()[ids]) ** 2) * (1900.0 if shin else 4200.0)
            penalty.append(distance.ravel())
    prev, penalty = np.array(prev), np.array(penalty)
    cost = (y.ravel() ** 2 + (h.ravel() - 0.1) ** 2) * 18
    links = []
    for xi in x:
        margin = np.minimum(width - abs(y) - 0.185, width - abs(y) - h)
        for (bx, by, bw, bh), block in zip(bounds, rubble):
            if abs(xi - bx) < bw + 0.19:
                if shin:
                    # The tibia slants inwards when straddling a block.
                    # The lower end of its capsule sweeps beyond the foot.
                    z = block["z_top"]
                    medial = np.maximum(0, h - 0.075) * max(0, z - 0.04) / 0.47
                    gap = np.maximum(abs(y - by) - h, h - abs(y - by) - medial) - bh
                    gap -= min(0.014, max(0, z - 0.07) * 0.24)
                else:
                    gap = abs(abs(y - by) - h) - bh
                margin = np.minimum(margin, np.maximum(gap, abs(xi - bx) - bw - (0.141 if shin else 0.105)))
        local = (np.maximum(0.0, desired - margin) / 0.025) ** 2 + (
            np.maximum(0.0, minimum - margin) / 0.007
        ) ** 2
        local += spread_penalty * ((h - 0.1) / 0.14) ** 2 + drift_penalty * (y / 0.24) ** 2
        values = cost[prev] + penalty
        back = np.argmin(values, axis=0)
        links.append(prev[back, gid.ravel()])
        cost = values[back, gid.ravel()] + local.ravel()
    j = int(np.argmin(cost + 18 * (y.ravel() ** 2 + (h.ravel() - 0.1) ** 2)))
    chosen = []
    for link in links[::-1]:
        chosen.append(j)
        j = link[j]
    chosen.reverse()
    ys = gaussian_filter1d(y.ravel()[chosen], 0.8) + ox
    hs = gaussian_filter1d(h.ravel()[chosen], 0.8)

    a = yaw + (angle - yaw + np.pi) % (2 * np.pi) - np.pi
    steps = []

    def add(center, spread, theta, n):
        foot = center + (-1) ** len(steps) * spread * direction(theta + np.pi / 2)
        steps.append((np.r_[foot, 0.0, theta], n, 5, 0.041))

    turn = 0.237 if fast else 0.20
    for i in range(int(abs(a - yaw) / turn)):
        add(start, 0.108, yaw + np.sign(a - yaw) * turn * (i + 1), 19)

    def blend(u):
        return u * u * (3 - 2 * u)

    k = int(
        np.ceil(max((left - start @ along) / (0.18 if fast else 0.155), abs(start @ side - ys[0]) / 0.048))
    )
    for u in np.arange(1, k + 1) / k:
        add(
            along * ((1 - u) * (start @ along) + u * left)
            + side * ((1 - blend(u)) * (start @ side) + blend(u) * ys[0]),
            (1 - u) * 0.106 + u * hs[0],
            a,
            21,
        )
    entry = len(steps)
    k = int(np.ceil((right - left) / (0.115 if shin else (0.156 if fast else 0.14))))
    for xi in np.linspace(left, right, k + 1)[1:]:
        add(xi * along + np.interp(xi, x, ys) * side, np.interp(xi, x, hs), a, 21)
    k = int(
        np.ceil(max((goal @ along - right) / (0.184 if fast else 0.167), abs(goal @ side - ys[-1]) / 0.055))
    )
    for u in np.arange(1, k + 1) / k:
        add(
            along * ((1 - u) * right + u * (goal @ along))
            + side * ((1 - blend(u)) * ys[-1] + blend(u) * (goal @ side)),
            (1 - u) * hs[-1] + u * 0.108,
            a,
            20,
        )
    add(goal, 0.108, a, 19)
    posture = (0.699, 0.27, 0.23) if shin else (0.669, 0.38, 0.34)
    g = Gait(start, yaw, steps, *posture)
    g.compact = True
    g.preview_at = 42
    g.other_map = (start, yaw, goal, boxes, not shin, extend, fast)
    g.sweep = (
        min(
            len(g.loads),
            55 + 21 * (entry + int(np.ceil((right - left) / (0.115 if shin else 0.14)))) + 36,
        ),
        along,
        side,
    )
    return g
