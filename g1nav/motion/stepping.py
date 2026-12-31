"""Contact-aware support search for low debris between parallel walls.

Build a directed graph of alternating soles. Use coordinates relative to the
corridor walls. A left and a right foot at the same point have
different shin and shoulder clearance. Re-evaluate the whole swing after
backtracking rather than checking only the landing.
"""

from math import ceil, pi

import numpy as np

from g1nav.hl.gait import Gait, direction, reference, smooth
from g1nav.motion.skills.rubble import Patches, axial_angle


class Corridor:
    def __init__(self, start, yaw, goal, boxes):
        self.start = np.asarray(start)
        self.goal = np.asarray(goal)
        self.yaw = yaw
        self.angle = axial_angle(boxes, goal - start)
        self.rot = direction(self.angle + np.array([0.0, pi / 2]))
        low = [b for b in boxes if b["z_top"] < 0.25]
        walls = [b for b in boxes if b["z_top"] >= 0.25]
        self.stones = Patches(low, self.rot, self.start)
        self.walls = Patches(walls, self.rot, self.start)
        # Unsigned distances are positive outside the corridor too. A graph
        # edge must not jump across a longitudinal wall to a fictitious lane.
        sides = self.walls.a[:, 0] > 2 * self.walls.a[:, 1]
        y = self.walls.c[sides, 1]
        thickness = self.walls.a[sides, 1]
        self.bounds = (
            np.max((y + thickness)[y < 0], initial=-1.2),
            np.min((y - thickness)[y > 0], initial=1.2),
        )
        self.lo = np.min(self.stones.c[:, 0] - self.stones.a[:, 0]) - 0.39
        self.hi = np.max(self.stones.c[:, 0] + self.stones.a[:, 0]) + 0.41
        self.end = (self.goal - self.start) @ self.rot.T

    def costs(self):
        x = np.linspace(self.lo, self.hi, ceil((self.hi - self.lo) / 0.029) + 1)
        y = np.arange(-1.08, 1.081, 0.013)
        mesh = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
        rock = self.stones
        soles = rock.clearance(mesh, (0.102, 0.036))
        # High obstacles can strike the tilted shin while the foot is flat.
        # Approximate its swept capsule from the ankle through mid-stance.
        mid = rock.clearance(mesh + [0.044, 0], (0.082, 0.066))
        shin = rock.clearance(mesh + [0.093, 0], (0.084, 0.073))
        base = np.minimum(soles, mid + np.clip(0.135 - rock.z, 0, 0.1))
        gap = np.minimum(base, shin + np.clip(0.178 - rock.z, 0, 0.13)).min(1)
        gap = gap.reshape(len(x), -1)
        foot = soles.min(1).reshape(gap.shape)
        wall = self.walls.clearance(mesh, (0.104, 0.036)).min(1).reshape(gap.shape)
        wall = np.minimum(wall, np.minimum(y - self.bounds[0], self.bounds[1] - y) - 0.036)
        inside = []
        for sign in (1, -1):
            center = mesh - [0, sign * 0.074]
            inside.append(self.walls.clearance(center, (0.13, 0.21)).min(1).reshape(gap.shape))
        return x, y, foot, gap, wall, np.stack(inside, axis=1)

    def path(self, grid, side, weight, width, limit, tight=False, margin=0.058):
        x, y, foot, gap, wall, inside = grid
        unit = np.minimum(foot, (1 - weight) * foot + weight * gap)
        penalty = (np.maximum(0.030 - unit, 0) / 0.020) ** 2 + np.maximum(0.006 - unit, 0) * 1780
        penalty += np.maximum((margin - 0.036 if tight else 0.08) - wall, 0) * 2800
        body = (np.maximum(0.056 - inside, 0) / 0.035) ** 2 + np.maximum(0.007 - inside, 0) * 410
        if tight:
            body = (np.maximum(-0.014 - inside, 0) / 0.035) ** 2 + np.maximum(-0.06 - inside, 0) * 680
        cost = np.full_like(body, np.inf)
        back = np.zeros_like(body, dtype=np.int32)
        nodes = [np.flatnonzero(row < 55) for row in penalty]
        for i, ids in enumerate(nodes):
            if not len(ids):
                continue
            for j in (0, 1):
                dy0 = y[ids] - (-1) ** j * width / 2 - side
                local = 1.1 + penalty[i, ids] + body[i, j, ids] + (dy0 / 0.46) ** 2
                if i == 0:
                    cost[i, j, ids] = local
                    continue
                for k in range(max(0, i - limit), i):
                    prev = nodes[k]
                    if not len(prev):
                        continue
                    dx = x[i] - x[k]
                    dy = (-1) ** j * (y[ids, None] - y[prev])
                    trans = ((dx - 0.157) / 0.11) ** 2 + ((dy - width) / 0.114) ** 2
                    trans += 15000 * (
                        np.maximum((0.076 if tight else 0.088) - dy, 0) ** 2 + np.maximum(dy - 0.326, 0) ** 2
                    )
                    trans += 3800 * np.maximum(np.hypot(dx, dy) - (0.391 if limit > 12 else 0.358), 0) ** 2
                    val = trans + cost[k, 1 - j, prev]
                    p = val.argmin(1)
                    total = val[np.arange(len(ids)), p] + local
                    mask = total < cost[i, j, ids]
                    cost[i, j, ids[mask]] = total[mask]
                    back[i, j, ids[mask]] = k * len(y) + prev[p[mask]]
        i = len(x) - 1
        j, k = np.unravel_index(cost[i].argmin(), cost[i].shape)
        if not np.isfinite(cost[i, j, k]):
            return None
        path = []
        while True:
            path.append([x[i], y[k]])
            if i == 0:
                break
            i, k = divmod(back[i, j, k], len(y))
            j = 1 - j
        return j, np.array(path[::-1])

    def walk(self, sign, path, height=0.673, lean=0.355, extra=0.067, duration=43):
        steps = []
        angles = self.yaw + (self.angle - self.yaw + pi) % (2 * pi) - pi

        def add(pt, theta, dur=20, ds=5, lift=0.042):
            steps.append((np.r_[self.start + pt @ self.rot, 0, theta], dur, ds, lift))

        entry = path[0] - [0, (-1) ** sign * 0.091]
        n = max(3, ceil(entry[0] / 0.173), ceil(abs(entry[1]) / 0.075), ceil(abs(angles - self.yaw) / 0.19))
        n += (n + 1 - sign) % 2
        for k in range(1, n):
            f = k / n
            add(
                [entry[0] * f, entry[1] * smooth(f) + (-1) ** len(steps) * 0.092],
                self.yaw + smooth(1.6 * f) * (angles - self.yaw),
            )
        lifts = []
        for i, p in enumerate(path):
            h = 0
            if i >= 2:
                a = path[i - 2]
                u = np.linspace(0, 1, 21)
                sweep = a + np.outer(u, p - a)
                clearance = self.stones.clearance(sweep, (0.116, 0.049))
                risk = clearance.min(0) < 0.024
                h = self.stones.z[risk].max(initial=0.0)
            if h > 0:
                lifts.append((len(steps), h))
                add(p, angles, max(duration, ceil(80 * np.linalg.norm(p - a))), 10, h + extra)
            else:
                add(p, angles, 24, 7)
        out = path[-1] - [0, (-1) ** (len(steps) - 1) * 0.092]
        n = max(2, ceil(np.linalg.norm(self.end - out) / 0.164), ceil(abs(out[1] - self.end[1]) / 0.077))
        for f in np.minimum(np.arange(1, n + 2) / n, 1.0):
            center = out + (self.end - out) * [f, smooth(f)]
            add(center + [0, (-1) ** len(steps) * 0.094], angles)
        g = Gait(self.start, self.yaw, steps, height, lean, lean)
        g.compact = g.rubble = True
        # Lift before advancing the foot, lower only once its heel clears.
        feet = g.feet[0]
        for i, h in lifts:
            k = 55 + sum(s[1] for s in steps[:i])
            j = i % 2
            n = steps[i][1] - steps[i][2]
            u = np.arange(n) / n
            begin, finish = feet[k, j].copy(), feet[k + n, j].copy()
            feet[k : k + n, j] = begin + smooth((u - 0.235) / 0.53)[:, None] * (finish - begin)
            feet[k : k + n, j, 2] = (h + extra) * smooth(u / 0.34) * smooth((1 - u) / 0.34)
        g.feet = reference(feet)
        return g

    def options(self):
        if self.lo < 0.8 or self.hi > self.end[0] - 0.40:
            return
        grid = self.costs()
        # Explore the wider flank first, breaking ties by the minimum
        # corridor width remaining after subtracting each stone.
        edges = [self.bounds[1] - 0.19, self.bounds[0] + 0.19, 0.0]

        def space(center):
            return np.min(abs(center - self.stones.c[:, 1]) - self.stones.a[:, 1])

        edges.sort(key=space, reverse=True)
        for margin, w in [(0.145, 0.53), (0.168, 0.91), (0.135, 0.23)]:
            for side in edges:
                sol = self.path(grid, side, w, 0.113, 15, True, margin)
                if sol is None:
                    continue
                for extra, duration in [(0.082, 45), (0.052, 36)]:
                    g = self.walk(*sol, height=0.682, lean=0.085, extra=extra, duration=duration)
                    xy = (g.feet[0][:, :, :2].mean(1) - self.start) @ self.rot.T
                    near = np.minimum(xy[:, 1] - self.bounds[0], self.bounds[1] - xy[:, 1])
                    g.twist = smooth((0.50 - near) / 0.15) * smooth(np.arange(len(near)) / 46)
                    yield g
        for side, w, width, limit in [
            (0, 1, 0.17, 11),
            (-0.46, 0.74, 0.153, 11),
            (0.46, 0.74, 0.153, 11),
            (0, 0.35, 0.20, 12),
            (0, 0.92, 0.135, 12),
        ]:
            sol = self.path(grid, side, w, width, limit)
            if sol is None:
                continue
            yield self.walk(*sol)
            yield self.walk(*sol, height=0.695, lean=0.27, extra=0.051, duration=50)
