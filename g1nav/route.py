"""Dijkstra planning on a rasterized obstacle map with clearance costs."""

import math

import numpy as np

RESEARCH_DEFAULTS = dict(
    step_over_m=0.25,
    hard_m=0.30,
    hard_fallback_m=(0.20,),
    w_clear=4.0,
    sigma=0.30,
    w_unknown=0.0,
    smooth_min_clear_m=0.45,
    smooth_cost_tol=0.0,
    margin_m=2.0,
    period_s=0.1,
    corner_guard=True,
    guard_m=1.0,
    guard_clear_m=0.6,
    guard_angle_deg=150.0,
    search="dijkstra",
    duck_block_m=None,
    sticky_m=None,
    margin_retry_m=None,
)

PLAY_ROUTE = {"hard_fallback_m": (0.2, 0.15, 0.1), "margin_retry_m": (4.0, None)}
DEFAULTS = dict(RESEARCH_DEFAULTS, **PLAY_ROUTE)

# Keys the research class accepts and ignores (shared SensorRoute / Route config).
IGNORED_KEYS = {"inflate_m", "grow_unknown_m", "duck_bottom_m", "resolution"}

MEMORY_RES = 0.05  # SensorMapMemory res
MEMORY_HALF_EXTENT = 6.0  # SensorMapMemory half_extent_m default
ORACLE_MARGIN_M = 2.5  # callback.oracle_memory margin_m default
OVERHEAD_MIN_BOTTOM_M = 0.8  # BoxPMap: boxes with z_bottom >= this are overhead, the rest give support


# ----------------------------------------------------------------------------------------------- exp
# Vectorized port of fdlibm e_exp.c (https://netlib.org/fdlibm/e_exp.c).
# Copyright (C) 2004 by Sun Microsystems, Inc. All rights reserved.
# Permission to use, copy, modify, and distribute this
# software is freely granted, provided that this notice
# is preserved.
# Only +, -, *, / and exact power-of-two
# scaling, so the result is the same bits wherever IEEE double arithmetic is.
_LN2HI, _LN2LO, _INVLN2 = 6.93147180369123816490e-01, 1.90821492927058770002e-10, 1.44269504088896338700e00
_P1, _P2, _P3 = 1.66666666666666019037e-01, -2.77777777770155933842e-03, 6.61375632143793436117e-05
_P4, _P5 = -1.65339022054652515390e-06, 4.13813679705723846039e-08
_O_THRESHOLD, _U_THRESHOLD = 7.09782712893383973096e02, -7.45133219101941108420e02


def exp_fdlibm(x):
    """exp(x) for a float64 array, bit-identical to fdlibm's __ieee754_exp."""
    x = np.array(x, dtype=np.float64, copy=True, ndmin=1)
    bits = x.view(np.uint64)
    hxs = (bits >> np.uint64(32)).astype(np.int64)
    xsb = (hxs >> 31) & 1
    hx = hxs & 0x7FFFFFFF
    sign = 1.0 - 2.0 * xsb  # +1 for x >= 0
    k = np.zeros(x.shape, dtype=np.int64)
    hi, lo = x.copy(), np.zeros_like(x)
    near = (hx > 0x3FD62E42) & (hx < 0x3FF0A2B2)  # 0.5 ln2 < |x| < 1.5 ln2
    far = hx >= 0x3FF0A2B2
    hi[near] = x[near] - sign[near] * _LN2HI
    lo[near] = sign[near] * _LN2LO
    k[near] = 1 - 2 * xsb[near]
    with np.errstate(invalid="ignore", over="ignore"):
        kf = np.trunc(_INVLN2 * x[far] + 0.5 * sign[far])
        kf = np.nan_to_num(kf, nan=0.0, posinf=0.0, neginf=0.0)
        k[far] = kf.astype(np.int64)
        hi[far] = x[far] - kf * _LN2HI
        lo[far] = kf * _LN2LO
        red = near | far
        xr = np.where(red, hi - lo, x)
        t = xr * xr
        c = xr - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
        y = np.where(red, 1.0 - ((lo - (xr * c) / (2.0 - c)) - hi), 1.0 - ((xr * c) / (c - 2.0) - xr))
        y = np.where(
            k >= -1021,
            np.ldexp(y, np.clip(k, -1021, 1024)),
            np.ldexp(y, np.clip(k + 1000, -1100, 1024)) * 9.33263618503218878990e-302,
        )
    tiny = hx < 0x3E300000  # |x| < 2**-28
    y[tiny] = 1.0 + x[tiny]
    big = hx >= 0x40862E42  # |x| >= 709.78: overflow / underflow / inf / nan
    if big.any():
        xb = x[big]
        y[big] = np.where(
            np.isnan(xb),
            xb + xb,
            np.where(xb > _O_THRESHOLD, np.inf, np.where(xb < _U_THRESHOLD, 0.0, y[big])),
        )
    return y


# ----------------------------------------------------------------------------------------------- oracle memory
def _inside_f32(cx, cy, box):
    """Rotated rectangle membership in single precision."""
    f = np.float32
    c, s = f(math.cos(-box["yaw"])), f(math.sin(-box["yaw"]))
    rx = cx - f(box["center_xy"][0])
    ry = cy - f(box["center_xy"][1])
    lx = c * rx - s * ry
    ly = s * rx + c * ry
    return (np.abs(lx) <= f(box["half_xy"][0])) & (np.abs(ly) <= f(box["half_xy"][1]))


class OracleMemory:
    """The perfect-observation sensor memory (`callback.oracle_memory`): `support` and `ceiling` hold the boxes' true
    support top and overhead underside in every cell of an n x n grid (cell (i, j) centre = lo + (i, j) * res)."""

    def __init__(self, boxes, origin_xy, goal_xy=None, margin_m=ORACLE_MARGIN_M, res=MEMORY_RES):
        if goal_xy is None:
            center, half = np.asarray(origin_xy, dtype=float), MEMORY_HALF_EXTENT
        else:
            s, g = np.asarray(origin_xy, dtype=float), np.asarray(goal_xy, dtype=float)
            center = 0.5 * (s + g)
            half = max(MEMORY_HALF_EXTENT, float(np.abs(g - s).max()) / 2 + margin_m)
        self.res = res
        self.lo = center - half
        self.n = n = int(round(2 * half / res)) + 1
        gx, gy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        centers = (np.stack([gx, gy], -1).reshape(-1, 2) * res + self.lo).astype(np.float32)
        cx, cy = centers[:, 0], centers[:, 1]
        sup = np.zeros(n * n, dtype=np.float32)
        ceil = np.full(n * n, 1e3, dtype=np.float32)
        for b in boxes:
            inside = _inside_f32(cx, cy, b)
            if b["z_bottom"] >= OVERHEAD_MIN_BOTTOM_M:
                ceil = np.where(inside, np.minimum(ceil, np.float32(b["z_bottom"])), ceil)
            else:
                sup = np.where(inside, np.maximum(sup, np.float32(b["z_top"])), sup)
        self.support = sup.astype(float).reshape(n, n)
        self.ceiling = ceil.astype(float).reshape(n, n)


def oracle_memory(boxes, origin_xy, goal_xy=None, margin_m=ORACLE_MARGIN_M):
    return OracleMemory(boxes, origin_xy, goal_xy, margin_m)


# ----------------------------------------------------------------------------------------------- route
def _hull_ring(ij):
    """Convex hull of integer cells (N, 2), counter-clockwise, collinear points dropped (Andrew's monotone chain)."""
    pts = sorted(set(map(tuple, ij.tolist())))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


class CostRoute:
    """`CostSensorRoute` on the oracle memory of `boxes` (see the module doc). Interface as the research class:
    `refresh(xy, t, force=False) -> bool`, `waypoint(xy, lookahead_m, update=True) -> (point, heading, remaining)`
    with monotone `progress`, attributes `path` (M, 2), `found`, `progress`, `arc`, `hard_used`, `path_cost`,
    `retry_log`, `corners`.

    `memory`: an object with `support` (n, n), `res`, `lo`, `n` (default: `oracle_memory(boxes, start, goal)` with the
    task extent, as Play's route_extent 'task'). `cfg`: keys of DEFAULTS (Play's fast profile unless overridden)."""

    def __init__(self, start_xy, goal_xy, boxes=(), memory=None, **cfg):
        unknown = sorted(set(cfg) - set(DEFAULTS) - IGNORED_KEYS)
        if unknown:
            raise TypeError(f"CostRoute: unknown config keys {unknown}")
        c = dict(DEFAULTS, **{k: v for k, v in cfg.items() if k in DEFAULTS})
        if c["search"] != "dijkstra":
            raise NotImplementedError("CostRoute ports search='dijkstra' only")
        if c["sticky_m"] is not None or c["duck_block_m"] is not None:
            raise NotImplementedError(
                "CostRoute does not port sticky_m / duck_block_m (off in Play's profiles)"
            )
        self.cfg = c
        for k, v in c.items():
            setattr(self, k, v)
        self.hard_fallback_m = tuple(c["hard_fallback_m"] or ())
        retry = c["margin_retry_m"]
        if retry is not None:
            if isinstance(retry, (int, float)):
                retry = (retry,)
            retry = tuple(None if m is None else float(m) for m in retry)
            if any(m is not None and not m > c["margin_m"] for m in retry):
                raise ValueError(
                    f"margin_retry_m entries must be None or larger than margin_m, got {retry!r}"
                )
        self.margin_retry_m = retry
        self.retry_log = None
        self.start = np.asarray(start_xy, dtype=float)
        self.goal = np.asarray(goal_xy, dtype=float)
        self.memory = oracle_memory(boxes, self.start, self.goal) if memory is None else memory
        self.res = float(self.memory.res)
        self.mem_lo = np.asarray(self.memory.lo, dtype=float)
        self.mem_n = int(self.memory.n)
        self.blockers = []
        self.corners = np.zeros((0, 2))
        self._field_cache, self._corner_cache, self._comp_cache = {}, {}, {}
        self.last_refresh = -np.inf
        self.refresh(self.start, 0.0, force=True)

    # ----- Route helpers (route.py) ----------------------------------------------------------------
    def cell(self, xy):
        ij = np.round((np.asarray(xy) - self.lo) / self.res).astype(int)
        return tuple(np.clip(ij, 0, np.array(self.shape) - 1))

    def center(self, ij):
        return np.asarray(ij, dtype=float) * self.res + self.lo

    def _nearest_free(self, ij):
        if not self.occupied[ij]:
            return ij
        free = np.argwhere(~self.occupied)
        d = np.linalg.norm(free - np.asarray(ij), axis=1)
        return tuple(free[np.argmin(d)])

    def project(self, xy):
        """Arc length of the nearest path point to `xy`."""
        p = np.asarray(xy, dtype=float)
        a, b = self.path[:-1], self.path[1:]
        seg = b - a
        l2 = (seg**2).sum(1) + 1e-12
        t = np.clip(((p - a) * seg).sum(1) / l2, 0, 1)
        d = np.linalg.norm(a + t[:, None] * seg - p, axis=1)
        j = int(np.argmin(d))
        return self.arc[j] + t[j] * math.sqrt(l2[j])

    def point(self, s):
        """(point, heading) at arc length `s` (clipped to the path)."""
        s = float(np.clip(s, 0, self.arc[-1]))
        j = min(int(np.searchsorted(self.arc, s, side="right")) - 1, len(self.path) - 2)
        seg = self.path[j + 1] - self.path[j]
        length = max(np.linalg.norm(seg), 1e-9)
        return self.path[j] + (s - self.arc[j]) / length * seg, math.atan2(seg[1], seg[0])

    # ----- fields ----------------------------------------------------------------------------------
    def _fields(self, step_over=None):
        """(occ, clearance, cost) on the full memory grid; cached (the oracle memory never changes)."""
        key = self.step_over_m if step_over is None else step_over
        if key not in self._field_cache:
            from scipy.ndimage import distance_transform_edt

            sup = np.asarray(self.memory.support, dtype=float)
            unknown = np.isnan(sup)
            occ = np.nan_to_num(sup, nan=0.0) > key
            if occ.any():
                d = np.maximum(distance_transform_edt(~occ) * self.res - 0.5 * self.res, 0.0)
            else:
                d = np.full(occ.shape, np.inf)
            cost = (
                1.0 + self.w_clear * exp_fdlibm(-d / self.sigma).reshape(d.shape) + self.w_unknown * unknown
            )
            self._field_cache[key] = (occ, d, cost)
        return self._field_cache[key]

    def _lookup(self, field, pts, outside):
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        ij = np.round((pts - self.mem_lo) / self.res).astype(int)
        inside = (ij >= 0).all(1) & (ij < self.mem_n).all(1)
        ij = np.clip(ij, 0, self.mem_n - 1)
        return np.where(inside, field[ij[:, 0], ij[:, 1]], outside)

    def clearance_at(self, pts):
        """Clearance (m) to the nearest obstacle at world points (N, 2); inf off-grid."""
        return self._lookup(self.clear_full, pts, np.inf)

    def cost_at(self, pts):
        return self._lookup(self.cost_full, pts, 1.0 + self.w_unknown)

    # ----- refresh / plan --------------------------------------------------------------------------
    def refresh(self, xy, t, force=False):
        """Replan from `xy` if at least `period_s` passed since the last refresh (or `force`). True if replanned."""
        if not force and t - self.last_refresh < self.period_s:
            return False
        self.start = np.asarray(xy, dtype=float)
        variants = [self.step_over_m]
        if self.step_over_m != RESEARCH_DEFAULTS["step_over_m"]:
            variants.append(RESEARCH_DEFAULTS["step_over_m"])  # body-aware grid has no path: the plain grid
        for step_over in variants:
            occ, self.clear_full, self.cost_full = self._fields(step_over)
            self._field_key = step_over
            if self._plan_on_fields():
                break
        self.retry_log = None
        if self._raw is None and self.margin_retry_m:
            occ, step_over = self._retry(variants, occ, step_over)
        self.body_aware_used = step_over == variants[0] and len(variants) > 1
        self._finish(occ, step_over, t)
        return True

    def _retry(self, variants, occ, step_over):
        keep = {
            k: getattr(self, k)
            for k in (
                "win",
                "lo",
                "shape",
                "clear",
                "cost",
                "occupied",
                "hard_used",
                "path_cost",
                "_found",
                "_raw",
                "clear_full",
                "cost_full",
                "raw_cells",
                "_field_key",
            )
        }
        for margin in self.margin_retry_m:
            for v in variants:
                o, self.clear_full, self.cost_full = self._fields(v)
                self._field_key = v
                if self._plan_on_fields(math.inf if margin is None else margin):
                    self.retry_log = dict(
                        found=True,
                        margin_m=margin,
                        keep_out=self.hard_used,
                        body_aware=v == variants[0] and len(variants) > 1,
                    )
                    return o, v
        for k, v in keep.items():
            setattr(self, k, v)
        self.retry_log = dict(found=False, margin_m=None, keep_out=None, body_aware=None)
        return occ, step_over

    def _plan_on_fields(self, margin=None):
        margin = self.margin_m if margin is None else margin
        pts = np.stack([self.start, self.goal])
        if math.isinf(margin):
            i0, i1 = np.zeros(2, dtype=int), np.full(2, self.mem_n - 1, dtype=int)
        else:
            i0 = np.floor((pts.min(0) - margin - self.mem_lo) / self.res).astype(int)
            i1 = np.ceil((pts.max(0) + margin - self.mem_lo) / self.res).astype(int)
        i0, i1 = np.clip(i0, 0, self.mem_n - 1), np.clip(i1, 0, self.mem_n - 1)
        self.win = (slice(i0[0], i1[0] + 1), slice(i0[1], i1[1] + 1))
        self.lo = self.mem_lo + i0 * self.res
        self.shape = (int(i1[0] - i0[0] + 1), int(i1[1] - i0[1] + 1))
        self.clear = self.clear_full[self.win]
        self.cost = self.cost_full[self.win]
        self.hard_used, self.path_cost, self.raw_cells = None, None, None
        self._found, raw = False, None
        for hard in (self.hard_m,) + self.hard_fallback_m:
            self.occupied = self.clear < hard
            if self.occupied.all():
                continue
            raw = self._search(hard)
            if raw is not None:
                self._found, self.hard_used = True, hard
                break
        self._raw = raw
        return raw is not None

    def _finish(self, occ, step_over, t):
        raw = self._raw
        self.path = np.stack([self.start, self.goal]) if raw is None else self._smooth(raw)
        if len(self.path) < 2:  # start and goal in one cell: the straight segment (as the research class)
            self.path = np.stack([self.start, self.goal])
        seg = np.diff(self.path, axis=0)
        self.arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
        self.progress = 0.0
        self.found = self._found
        if self.corner_guard:
            if step_over not in self._corner_cache:
                self._corner_cache[step_over] = self._corners(occ)
            self.corners = self._corner_cache[step_over]
        else:
            self.corners = np.zeros((0, 2))
        self.last_refresh = t

    def _components(self, hard):
        """8-connected components (the search graph's connectivity) of the full memory grid's cells with clearance >=
        `hard`; built after the first failed search at that keep-out (see _search)."""
        key = (self._field_key, hard)
        if key not in self._comp_cache:
            from scipy.ndimage import label

            self._comp_cache[key] = label(~(self.clear_full < hard), structure=np.ones((3, 3), dtype=bool))[0]
        return self._comp_cache[key]

    def _search(self, hard):
        s = self._nearest_free(self.cell(self.start))
        g = self._nearest_free(self.cell(self.goal))
        key = (self._field_key, hard)
        if (
            key in self._comp_cache
        ):  # different full-grid components: no window path either (same None, no search)
            lab, i0 = self._comp_cache[key], [w.start for w in self.win]
            if lab[s[0] + i0[0], s[1] + i0[1]] != lab[g[0] + i0[0], g[1] + i0[1]]:
                return None
        cells = self._dijkstra(s, g)
        if cells is None:
            self._components(hard)
            return None
        self.raw_cells = cells
        raw = [self.center(c) for c in cells]
        raw[0], raw[-1] = self.start, self.goal
        return np.array(raw)

    def _edges(self):
        H, W = self.shape
        idx = np.arange(H * W).reshape(H, W)
        free = ~self.occupied
        rows, cols, wts = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            si = slice(max(0, -di), H - max(0, di))
            sj = slice(max(0, -dj), W - max(0, dj))
            ti = slice(si.start + di, si.stop + di)
            tj = slice(sj.start + dj, sj.stop + dj)
            m = free[si, sj] & free[ti, tj]
            w = math.hypot(di, dj) * 0.5 * (self.cost[si, sj] + self.cost[ti, tj])
            rows.append(idx[si, sj][m])
            cols.append(idx[ti, tj][m])
            wts.append(w[m])
        return np.concatenate(rows), np.concatenate(cols), np.concatenate(wts)

    def _dijkstra(self, s, g):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra

        H, W = self.shape
        a, b, w = self._edges()
        graph = csr_matrix((w, (a, b)), shape=(H * W, H * W))
        si, gi = s[0] * W + s[1], g[0] * W + g[1]
        dist, pred = dijkstra(graph, directed=False, indices=si, return_predecessors=True)
        if not np.isfinite(dist[gi]):
            return None
        self.path_cost = float(dist[gi]) * self.res
        out, cur = [], gi
        while cur != si:
            out.append((int(cur // W), int(cur % W)))
            cur = pred[cur]
        out.append((int(si // W), int(si % W)))
        return out[::-1]

    def _smooth(self, raw):
        """Greedy line-of-sight shortcutting that keeps clearance and (smooth_cost_tol) cost (research _smooth)."""
        n = len(raw)
        if n <= 2:
            return raw
        dr = self.clearance_at(raw)
        cr = self.cost_at(raw)
        seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg * 0.5 * (cr[:-1] + cr[1:]))])
        out, i = [raw[0]], 0
        while i < n - 1:
            j = i + 1
            js = np.arange(i + 2, n)
            if len(js):
                a, b = raw[i], raw[js]
                length = np.linalg.norm(b - a, axis=1)
                kj = self.sample_count(length)
                k = int(kj.max())
                tt = np.minimum(np.arange(k)[None, :] / (kj[:, None] - 1), 1.0)
                pts = (a + tt[..., None] * (b - a)[:, None, :]).reshape(-1, 2)
                d = self.clearance_at(pts).reshape(len(js), k)
                thr = np.minimum(self.smooth_min_clear_m, np.minimum.accumulate(dr[i:])[js - i])
                ok = d.min(1) >= thr - 1e-9
                if self.smooth_cost_tol is not None:
                    c = self.cost_at(pts).reshape(len(js), k)
                    real = np.arange(k)[None, :] < kj[:, None]
                    seg_cost = length * (c * real).sum(1) / kj
                    ok &= seg_cost <= (1.0 + self.smooth_cost_tol) * (cum[js] - cum[i]) + 1e-9
                valid = np.flatnonzero(ok)
                if len(valid):
                    j = int(js[valid[-1]])
            out.append(raw[j])
            i = j
        return np.array(out)

    def sample_count(self, length):
        """Samples per segment for the clearance check (spacing <= res / 4)."""
        return np.ceil(np.asarray(length) / (0.25 * self.res)).astype(int) + 1

    # ----- corner guard ----------------------------------------------------------------------------
    def _corners(self, occ):
        """Convex-hull vertices (interior angle <= guard_angle_deg) of each obstacle component (components: 8-connected
        after a one-cell cross dilation, as the research class)."""
        from scipy.ndimage import binary_dilation, label

        if not occ.any():
            return np.zeros((0, 2))
        lab, n = label(binary_dilation(occ), structure=np.ones((3, 3), dtype=bool))
        out = []
        cos_max = math.cos(math.radians(self.guard_angle_deg))
        for k in range(1, n + 1):
            cells = np.argwhere((lab == k) & occ)
            if len(cells) <= 2:
                out.extend(cells * self.res + self.mem_lo)
                continue
            ring = np.array(_hull_ring(cells)) * self.res + self.mem_lo
            prev, nxt = np.roll(ring, 1, 0) - ring, np.roll(ring, -1, 0) - ring
            cos = (prev * nxt).sum(1) / (np.linalg.norm(prev, axis=1) * np.linalg.norm(nxt, axis=1) + 1e-12)
            out.extend(ring[cos >= cos_max])
        return np.array(out).reshape(-1, 2)

    def _guard(self, xy, target):
        if not len(self.corners):
            return target
        near = self.corners[np.linalg.norm(self.corners - xy, axis=1) <= self.guard_m]
        if not len(near):
            return target
        d = np.linalg.norm(near - target, axis=1)
        k = int(np.argmin(d))
        if d[k] >= self.guard_clear_m or d[k] < 1e-6:
            return target
        moved = near[k] + (target - near[k]) / d[k] * self.guard_clear_m
        if self.clearance_at(moved[None])[0] < self.hard_m:
            return target
        return moved

    def waypoint(self, xy, lookahead_m, update=True):
        """(point, heading, remaining arc) `lookahead_m` ahead of the robot's projection (monotone progress); the
        point is pushed away from a nearby obstacle corner by the corner guard."""
        s = max(self.progress, self.project(xy))
        if update:
            self.progress = s
        target, heading = self.point(s + lookahead_m)
        remaining = float(self.arc[-1] - s)
        if self.corner_guard:
            target = self._guard(np.asarray(xy, dtype=float), np.asarray(target, dtype=float))
        return target, heading, remaining

    def min_path_clearance(self, step_m=0.025):
        """Lowest memory clearance along the current path (diagnostic)."""
        pts = [self.path[0]]
        for a, b in zip(self.path[:-1], self.path[1:]):
            k = int(np.ceil(np.linalg.norm(b - a) / step_m)) + 1
            pts.extend(a + np.linspace(0, 1, k)[1:, None] * (b - a))
        return float(self.clearance_at(np.array(pts)).min())


# ----------------------------------------------------------------------------------------------- goal function
