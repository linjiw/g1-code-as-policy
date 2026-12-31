"""Plan in the available floor space using distances to oriented rectangles."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from g1nav.hl.gait import Gait, direction, reference, smooth
from g1nav.hl.path import Style, arc_length, choose_style, curve, footsteps


class Field:
    def __init__(self, boxes):
        self.centers = np.array([b["center_xy"] for b in boxes])
        self.half = np.array([b["half_xy"] for b in boxes])
        self.bottom = np.array([b["z_bottom"] for b in boxes])
        self.top = np.array([b["z_top"] for b in boxes])
        a = np.array([b["yaw"] for b in boxes])
        self.axes = np.stack([direction(a), direction(a + np.pi / 2)], axis=1)
        self.solid = (self.bottom < 0.65) | (
            (self.bottom < 0.86)
            & ((self.half.max(1) < 0.48) | ((self.half.max(1) < 0.76) & (self.half.min(1) < 0.16)))
        )

    def query(self, points):
        offset = points[:, None] - self.centers
        local = np.einsum("nki,kji->nkj", offset, self.axes)
        ext = abs(local) - self.half
        vec = np.maximum(ext, 0) * np.sign(local)
        dist = np.linalg.norm(vec, axis=2)
        normal = np.einsum("nkj,kji->nki", vec, self.axes) / np.maximum(dist[:, :, None], 1.0e-8)
        return dist, normal

    def grid(self, start, goal, step=0.041):
        reach = 1.65
        lo = np.minimum(
            np.minimum(start, goal) - reach, (self.centers - self.half.max(1)[:, None]).min(0) - 0.12
        )
        hi = np.maximum(
            np.maximum(start, goal) + reach, (self.centers + self.half.max(1)[:, None]).max(0) + 0.12
        )
        x, y = [np.arange(a, b, step) for a, b in zip(lo, hi, strict=True)]
        gap = np.ones((len(x), len(y))) * 2.0
        roof = np.full_like(gap, 2.0)
        for center, half, axes, z, solid in zip(
            self.centers, self.half, self.axes, self.bottom, self.solid, strict=True
        ):
            span = abs(axes).T @ half + 1.05
            i, j = [
                slice(*np.searchsorted(a, [b - h, b + h]))
                for a, b, h in zip((x, y), center, span, strict=True)
            ]
            u = (x[i] - center[0])[:, None]
            v = (y[j] - center[1])[None, :]
            dx, dy = [np.maximum(abs(u * a + v * b) - r, 0) for (a, b), r in zip(axes, half, strict=True)]
            dist = np.hypot(dx, dy)
            if solid:
                gap[i, j] = np.minimum(gap[i, j], dist)
            elif z < 1.14:
                roof[i, j] = np.minimum(roof[i, j], np.where(dist < 0.26, z, 2.0))
        cost = 1 + 1.4 * np.exp(np.clip((0.36 - gap) * 12, -10, 10)) + np.maximum(1.09 - roof, 0) * 2
        grid = np.arange(gap.size).reshape(gap.shape)

        def nearest(pt):
            return int(grid[tuple(np.rint((pt - lo) / step).astype(int))])

        s, t = nearest(start), nearest(goal)
        ids = gap > 0.114
        ids.flat[s] = ids.flat[t] = True
        rows = []
        cols = []
        weights = []
        for a, b in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            one = (slice(0, len(x) - a), slice(max(0, -b), len(y) - max(0, b)))
            two = (slice(a, None), slice(max(0, b), len(y) - max(0, -b)))
            good = ids[one] & ids[two]
            rows.append(grid[one][good])
            cols.append(grid[two][good])
            weights.append((cost[one][good] + cost[two][good]) * np.hypot(a, b))
        graph = csr_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(grid.size, grid.size),
        )
        dist, prev = dijkstra(graph, directed=False, indices=s, return_predecessors=True)
        if not np.isfinite(dist[t]):
            return None
        path = [t]
        while path[-1] != s:
            path.append(prev[path[-1]])
        return lo + step * np.array(np.unravel_index(path[::-1], grid.shape)).T

    def path(self, start, goal, fallback):
        line = self.grid(start, goal)
        if line is None:
            line = fallback.path.copy()
        if len(line) < 2:
            line = np.array([start, goal])
        line[0], line[-1] = start, goal
        path = curve(line, arc_length(line), spacing=0.038, sigma=4)
        # Move the last foothold inwards when an arbitrary goal lies next to a wall.
        for _ in range(13):
            dist, norm = self.query(path)
            radius = np.minimum(0.39, dist[:, self.solid].min(1, keepdims=True) + 0.065)
            rep = np.maximum(0, radius - dist) * self.solid
            # Reserve head and arm clearance for turning towards a subsequent goal.
            rep[-1] += np.maximum(0, 0.48 - dist[-1]) * ((self.bottom < 0.87) & ~self.solid)
            force = (rep[:, :, None] * norm).sum(axis=1)
            force = gaussian_filter1d(force, 1.1, axis=0)
            smooth_path = gaussian_filter1d(path, 2, axis=0, mode="nearest")
            path[1:-1] += 0.47 * force[1:-1] + 0.23 * (smooth_path[1:-1] - path[1:-1])
            path[-1] += 0.40 * force[-1]
            diff = path[-1] - goal
            path[-1] = goal + diff * min(1.0, 0.145 / (np.linalg.norm(diff) + 1e-9))
        return curve(path, arc_length(path), spacing=0.02, sigma=2.4)

    def door_axis(self, path):
        # Connect the nearest corner of the opposite jamb to the face of a thin hinged leaf.
        for j in np.flatnonzero((self.top > 1.5) & (self.half.min(1) < 0.035) & (self.half.max(1) > 0.25)):
            origin = self.centers[j]
            t = self.axes[j, self.half[j].argmax()]
            for i in np.flatnonzero((self.top > 1.5) & (self.half.min(1) < 0.12) & (self.half.max(1) > 0.38)):
                if i == j:
                    continue
                n = self.axes[i, self.half[i].argmin()]
                if abs(n @ t) < 0.18 or abs(n @ t) > 0.95:
                    continue
                corners = (
                    self.centers[i]
                    + (self.half[i] * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])) @ self.axes[i]
                )
                along = (corners - origin) @ t
                on = origin + np.outer(along, t)
                gaps = np.linalg.norm(corners - on, axis=1) - min(self.half[j])
                gaps[abs(along) > max(self.half[j])] = np.inf
                k = gaps.argmin()
                w = gaps[k]
                if not 0.32 < w < 0.62:
                    continue
                away = on[k] - corners[k]
                away /= np.linalg.norm(away)
                center = corners[k] + 0.5 * w * away
                a = (path - center) @ t
                crosses = np.flatnonzero(a[:-1] * a[1:] <= 0)
                for q in crosses:
                    if np.linalg.norm(path[q] - center) > 0.16:
                        continue
                    return center, t * np.sign(a[q + 1] - a[q])
        return None

    def align(self, path, axis):
        center, t = axis
        arc = arc_length(path)
        index = np.argmin(np.linalg.norm(path - center, axis=1))
        x = arc - arc[index]
        straight = center + np.outer(x, t)
        weight = smooth((0.74 - abs(x)) / 0.54) * smooth(np.minimum(arc, arc[-1] - arc) / 0.35)
        path = path + weight[:, None] * (straight - path)
        return curve(path, arc_length(path), spacing=0.02, sigma=4)


def gait(start, goal, boxes, yaw, route):
    if not any(b["z_bottom"] < 0.65 for b in boxes):
        from g1nav.hl.path import plan_gait

        return plan_gait(route, yaw, boxes)
    field = Field(boxes)
    # A requested goal center can even lie inside furniture. Approach the free
    # edge of its acceptance disk. The Arena keeps the original world goal.
    if field.query(goal[None])[0][0, field.solid].min() < 0.18:
        pts = goal + 0.235 * direction(np.linspace(0, 2 * np.pi, 128, endpoint=False))
        clearance = field.query(pts)[0][:, field.solid].min(1)
        goal = pts[np.argmax(clearance - 0.025 * np.linalg.norm(pts - start, axis=1))]
    points = field.path(start, goal, route)
    axis = field.door_axis(points)
    if axis is not None:
        points = field.align(points, axis)
    dist, _ = field.query(points)
    low = np.min(
        field.bottom[(~field.solid) & (dist.min(axis=0) < np.where(field.bottom < 0.85, 0.37, 0.25))],
        initial=2.0,
    )
    # Anticipate the smoothing induced by the forward balance dynamics at tight bends.
    if axis is None:
        arc = arc_length(points)
        bend = points - gaussian_filter1d(points, 12, axis=0)
        weight = smooth((0.34 - dist[:, field.solid].min(1)) / 0.12) * smooth(
            np.minimum(arc, arc[-1] - arc) / 0.54
        )
        weight = gaussian_filter1d(weight, 8) * smooth(np.minimum(arc, arc[-1] - arc) / 0.40)
        points += (
            weight[:, None] * bend * np.minimum(1.4, 0.036 / (1.0e-8 + np.linalg.norm(bend, axis=1)[:, None]))
        )
    narrow = np.min(dist[:, field.solid], initial=1.0) < 0.284
    door = axis is not None
    style = choose_style(low, None, None, None)
    if narrow and low > 1.055:
        style = Style(0.682, 0.50, 0.46, 0.184, 0.082, 0.038, 18)
    if np.min(dist[:, field.solid]) < 0.228 and low > 1.055:
        style = Style(0.682, 0.50, 0.46, 0.165, 0.067, 0.039, 17)
    if door:
        style = Style(0.705, 0.11, 0.10, 0.158, 0.078, 0.037, 19)
    if low < 0.745 and arc_length(points)[-1] > 5.0:
        style = style._replace(stride=0.096)
        # Brake inside the goal disk after a long crawl, saving 12 cm of deep squats.
        points = points[:-6]
        dist = dist[:-6]
    if 0.745 <= low < 0.85 and arc_length(points)[-1] > 4.3:
        style = style._replace(stride=0.138, ticks=16)
    # In clutter, heading corrections can accumulate over successive turns.
    # Keep a shorter step and avoid the fast cadence, even with local clearance.
    cautious = np.count_nonzero(field.solid) >= 24 and not door and not narrow and low > 1.055
    if cautious:
        style = style._replace(stride=0.187)
    steps = footsteps(points, start, yaw, style, [], None)
    # Speed up only when clear of the ceiling. Keep the shorter stride and
    # longer support period throughout the actual passage.
    if low < 0.745 and len(steps) > 60:
        step_points = np.array([pose[:2] for pose, *_ in steps])
        ceiling = np.min(field.query(step_points)[0][:, ~field.solid], axis=1)
        steps = [
            (pose, 12, 3, lift) if d > 0.65 else (pose, duration, ds, lift)
            for d, (pose, duration, ds, lift) in zip(ceiling, steps, strict=True)
        ]
    # Trade some double-support time for progress on long clear stretches.
    if door and len(steps) > 52:
        steps = [
            (pose, 17 if np.linalg.norm(pose[:2] - axis[0]) < 1.05 else 16, 4, lift)
            for pose, _, _, lift in steps
        ]
    if not cautious and not narrow and style.height >= 0.68 and len(steps) > 46:
        steps = [(pose, 17, 4, lift) for pose, _, _, lift in steps]
    g = Gait(start, yaw, steps, style.height, style.pitch, style.waist)
    g.compact = low >= 0.745
    if door and low < 1.27:
        q = g.posture[0]
        feet = g.feet[0][:, :, :2].mean(1)
        # Stand up to squeeze past the jamb, crouch on either side of it.
        center, _ = axis
        weight = smooth((np.linalg.norm(feet - center, axis=1) - 0.43) / 0.82)
        weight = gaussian_filter1d(weight, 7) * smooth((np.arange(len(q)) - 8) / 42)
        q[:, [0, 1, 3]] += weight[:, None] * np.array([-0.053, 0.49, 0.38])
        g.posture = reference(q)
    if low < 0.85:
        q = g.posture[0]
        t = np.arange(len(q))
        q[:, [0, 1, 3]] += (
            smooth((t - 9) / 38)
            * (1 - smooth((t - 60) / 50))
            * smooth((dist[0, ~field.solid].min() - 0.39) / 0.32)
        )[:, None] * np.array([0.56 - style.height, 0.60 - style.pitch, 0.45 - style.waist])
        g.posture = reference(q)
    # Narrow passages need a slimmer transverse profile than an upright frontal gait.
    ctr = g.feet[0][:, :, :2].mean(1)
    gaps = np.min(dist[:, field.solid], axis=1)
    if low < 0.85 and gaps[0] < 0.50 and dist[0, ~field.solid].min() > 1.3:
        q = g.posture[0]
        lift = 1 - smooth((np.linalg.norm(ctr - start, axis=1) - 0.20) / 0.67)
        lift = gaussian_filter1d(lift, 9) * smooth((np.arange(len(q)) - 8) / 38)
        q[:, [0, 1, 3]] += lift[:, None] * (np.array([0.65, 0.24, 0.18]) - q[:, [0, 1, 3]])
        g.posture = reference(q)
    if gaps[0] < 0.33 and (low > 1.05 or (low > 0.94 and dist[0, ~field.solid].min() > 0.8)):
        q = g.posture[0]
        lift = 1 - smooth((np.linalg.norm(ctr - start, axis=1) - 0.28) / 0.70)
        lift = gaussian_filter1d(lift, 8) * smooth((np.arange(len(q)) - 8) / 38)
        q[:, [0, 1, 3]] += lift[:, None] * (np.array([0.70, 0.08, 0.06]) - q[:, [0, 1, 3]])
        g.posture = reference(q)
    # A torso twist raises the head, so suppress it underneath low crossbars.
    overhead = np.min(np.where((field.bottom < 1.29) & ~field.solid, dist, 9.0), axis=1)
    tight = points[(gaps < 0.231) & (overhead > 0.67)]
    if len(tight):
        close = np.min(np.linalg.norm(ctr[:, None] - tight[None, ::4], axis=2), axis=1)
        weight = smooth((1.15 - close) / 0.56)
        weight = gaussian_filter1d(weight, 6) * smooth(np.arange(len(weight)) / 40)
        ramp = np.minimum(np.arange(len(weight)) + 5, len(weight) - 1)
        g.twist = weight[ramp]
        q = g.posture[0]
        q[:, [0, 1, 3]] += weight[:, None] * (np.array([0.692, 0.045, 0.04]) - q[:, [0, 1, 3]])
        g.posture = reference(q)
    return g
