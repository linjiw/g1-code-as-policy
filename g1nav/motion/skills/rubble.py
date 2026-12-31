"""Alternating-foot dynamic programming over a strip of broken ground."""

from math import ceil, pi

import numpy as np

from g1nav.hl.gait import Gait, direction, reference, smooth


def axial_angle(boxes, goal):
    direction0 = np.arctan2(goal[1], goal[0])
    walls = [b for b in boxes if b["z_top"] > 1.45]
    if not walls:
        return direction0
    angles = np.array([b["yaw"] + pi / 2 * (b["half_xy"][1] > b["half_xy"][0]) for b in walls])
    return direction0 + np.median((angles - direction0 + pi / 2) % pi - pi / 2)


class Patches:
    def __init__(self, boxes, rot, origin):
        self.c = (np.array([b["center_xy"] for b in boxes]) - origin) @ rot.T
        self.h = np.array([b["half_xy"] for b in boxes])
        self.z = np.array([b["z_top"] for b in boxes])
        u = np.array([b["yaw"] for b in boxes])
        self.r = np.stack([direction(u), direction(u + pi / 2)], 1) @ rot.T
        self.a = np.einsum("bij,bi->bj", abs(self.r), self.h)

    def clearance(self, points, foot=(0.109, 0.037)):
        dx = points[:, None, :] - self.c
        local = np.einsum("pbi,bji->pbj", dx, self.r)
        d0 = (abs(dx) - (self.a + foot)).max(2)
        d1 = (abs(local) - (self.h + abs(self.r) @ foot)).max(2)
        return np.maximum(d0, d1)

    def lane(self, lo, hi, adaptive=False, relax=False):
        # DAG over admissible foot centers, with variable forward stride.
        # Each layer advances along the corridor. Edges alternate support.
        x = np.linspace(lo, hi, ceil((hi - lo) / 0.032) + 1)
        y = np.arange(-0.78, 0.781, 0.012)
        points = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
        dist = self.clearance(points)
        shin = self.clearance(points + [0.035, 0], (0.098, 0.078))
        extra = np.clip((0.115 - self.z) * 1.3, 0, 0.105)
        gap = np.minimum(dist, shin + extra).min(1)
        wall = np.min(np.where(self.z > 1.0, dist, 1.0), axis=1)
        penalty = (np.maximum(0, 0.037 - gap) / 0.021) ** 2 + np.maximum(0, 0.009 - gap) * (
            1200 if relax else 680
        )
        penalty += np.maximum(0.209 - wall, 0) ** 2 * 14000
        penalty = penalty.reshape(len(x), len(y))
        # Retain the least bad landing even for an unusually dense row.
        nodes = [np.flatnonzero(row < (92 if relax else 38)) for row in penalty]
        cost = np.full((len(x), 2, len(y)), np.inf)
        back = np.zeros_like(cost, dtype=int)
        for i, ids in enumerate(nodes):
            if not len(ids):
                continue
            for j in range(2):
                local = penalty[i, ids] + 0.95 + ((y[ids] - (-1) ** j * 0.096) / 0.49) ** 2
                if i == 0:
                    cost[i, j, ids] = local
                    continue
                for k in range(max(0, i - (11 if relax else 9)), i):
                    before = nodes[k]
                    if not len(before):
                        continue
                    dx = x[i] - x[k]
                    dy = (-1) ** j * (y[ids, None] - y[before])
                    trans = ((dx - 0.157) / 0.104) ** 2 + ((dy - 0.163) / 0.103) ** 2
                    trans += 13000 * (
                        np.maximum(0, (0.076 if relax else 0.094) - dy) ** 2 + np.maximum(0, dy - 0.307) ** 2
                    )
                    trans += 2500 * np.maximum(0, np.hypot(dx, dy) - (0.374 if relax else 0.342)) ** 2
                    val = trans + cost[k, 1 - j, before]
                    take = val.argmin(1)
                    z = val[np.arange(len(ids)), take] + local
                    good = z < cost[i, j, ids]
                    cost[i, j, ids[good]] = z[good]
                    back[i, j, ids[good]] = k * len(y) + before[take[good]]
        j, k = np.unravel_index(cost[-1].argmin(), cost[-1].shape)
        if not np.isfinite(cost[-1, j, k]):
            if not relax:
                return self.lane(lo, hi, relax=True)
            raise ValueError("no foothold chain")
        i = len(x) - 1
        path = [[x[i], y[k]]]
        while i:
            i, k = divmod(back[i, j, k], len(y))
            j = 1 - j
            path.append([x[i], y[k]])
        path = np.array(path[::-1])
        if adaptive and not relax and self.clearance(path).min() < 0.002:
            return self.lane(lo, hi, relax=True)
        return int(j), path


def traverse(start, goal, boxes, yaw, blocks, angle=0.0, adaptive=True):
    a = axial_angle(boxes, goal - start) + angle
    rot = direction(a + np.array([0.0, pi / 2]))
    origin = start.copy()
    field = Patches(boxes, rot, origin)
    stones = Patches(blocks, rot, origin)
    lo = (stones.c[:, 0] - stones.a[:, 0]).min() - 0.37
    hi = (stones.c[:, 0] + stones.a[:, 0]).max() + 0.41
    sign, path = field.lane(lo, hi, adaptive)
    steps = []

    def step(pt, angle, dur=19, ds=5, lift=0.04):
        steps.append((np.r_[origin + pt @ rot, 0, angle], dur, ds, lift))

    entry = path[0] - [0, (-1) ** sign * 0.092]
    count = ceil(entry[0] / 0.18)
    count += (count + 1 - sign) % 2
    for k in range(1, count):
        u = k / count
        step(u * entry + [0, (-1) ** (k - 1) * 0.094], yaw + smooth(u * 1.7) * (a - yaw))
    swings = []
    for j, p in enumerate(path):
        if j >= 2:
            prev = path[j - 2]
            pts = prev + np.linspace(0, 1, 15)[:, None] * (p - prev)
            clearance = stones.clearance(pts)
            h = np.max(np.where(clearance.min(0) < 0.027, stones.z, 0))
        else:
            h = 0
        if h > 0:
            swings.append((len(steps), h))
            step(p, a, 63, 15, h + 0.058) if p[0] - prev[0] > 0.63 else step(p, a, 41, 9, h + 0.058)
        else:
            step(p, a, 24, 7, 0.043)
    endpoint = (goal - origin) @ rot.T
    out = path[-1] - [0, (-1) ** (len(steps) - 1) * 0.092]
    count = max(1, ceil(np.linalg.norm(endpoint - out) / 0.18))
    for k in range(count + 1):
        step(
            out + (endpoint - out) * min(1, (k + 1) / count) + [0, (-1) ** len(steps) * 0.095],
            a,
        )
    longstep = np.max(np.diff(path[:, 0])) > 0.305
    g = Gait(start, yaw, steps, 0.648 if longstep else 0.682, 0.38, 0.38)
    g.compact = True
    g.rubble = True
    feet = g.feet[0]
    for i, h in swings:
        k = 55 + sum(s[1] for s in steps[:i])
        j = i % 2
        duration = steps[i][1] - steps[i][2]
        u = np.arange(duration) / duration
        begin, finish = feet[k, j].copy(), feet[k + duration, j].copy()
        feet[k : k + duration, j] = begin + smooth((u - 0.25) / 0.50)[:, None] * (finish - begin)
        feet[k : k + duration, j, 2] = (h + 0.056) * smooth(u / 0.36) * smooth((1 - u) / 0.36)
    g.feet = reference(feet)
    return g
