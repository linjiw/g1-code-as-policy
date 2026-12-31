"""Check full continuous routes before committing to a series of platform transfers."""

import numpy as np

from .library import lanes, preview


def continuous(planner, start, yaw, boxes, waypoints, original):
    if (
        planner.ordered
        or len(waypoints) < 3
        or not any(0 < b["z_top"] <= 0.17 and max(b["half_xy"]) > 0.31 for b in boxes)
    ):
        return original
    targets = np.asarray(waypoints)

    def finishes(g):
        count, _ = preview.progress(
            planner.model, planner.pd, planner.initial, g, targets, planner.deadline, allow_steps=True
        )
        return count == len(targets)

    if finishes(original):
        return original
    for stride, duration, level, lean, rise, pad in [
        (0.268, 14, 0.65, 0.31, 23, 0.0),
        (0.256, 14, 0.643, 0.36, 25, 0.018),
        (0.265, 14, 0.65, 0.32, 21, 0.0),
        (0.246, 15, 0.65, 0.34, 25, 0.0),
    ]:
        candidate = lanes.sprint(
            start,
            yaw,
            boxes,
            targets,
            stride=stride,
            duration=duration,
            level=level,
            lean=lean,
            rise=rise,
            adaptive=True,
            pad_shift=pad,
        )
        if candidate is not None and finishes(candidate):
            # Even short ledges can create high acceleration at touchdown.
            # Use the same contact-residual feedback as on fast arcs.
            candidate.stepping_tour = True
            return candidate
    return original


def near_edge(planner, q, boxes, goal, g):
    """Approach goals just inside a platform without stepping onto its edge."""
    from copy import deepcopy

    from g1nav.hl.gait import direction, smooth
    from g1nav.hl_clean.schedule import adjust

    if not hasattr(g, "feet"):
        return platform_finish(planner, q, boxes, goal, g)
    if len(g.loads) <= 175:
        return g
    feet = g.feet[0][-1, :, :2]
    center = feet.mean(0)
    for box in boxes:
        if not 0 < box["z_top"] <= 0.245:
            continue
        half = np.asarray(box["half_xy"])
        axes = direction(box["yaw"] + np.array([0.0, np.pi / 2]))
        if np.any(abs(axes @ (goal - box["center_xy"])) > half):
            continue
        if np.linalg.norm(goal - center) < 0.38:
            continue
        normal = axes[half.argmin()]
        if normal @ (goal - center) < 0:
            normal = -normal
        projection = feet @ normal
        if np.ptp(projection) < 0.11:
            continue
        # Keep the near foot short of the lip. Advance the far foot further
        # and shift load gradually into the final double support.
        counts = g.moving.cumsum(0)
        swing = smooth((counts - counts[-1] + 38) / 38)
        reach = np.where(projection > projection.mean(), 0.031, 0.081)
        transfer = smooth((np.arange(len(g.loads)) - len(g.loads) + 138) / 48)
        for shift in (0.09, 0.12, 0.065):
            h = deepcopy(g)
            adjust(h, (swing * reach)[:, :, None] * normal)
            h.dcm += transfer[:, None] * shift * normal
            if preview.progress(planner.model, planner.pd, q, h, [goal], planner.deadline)[0]:
                return h
    return g


def platform_finish(planner, q, boxes, goal, gait):
    """Compare a low step with a flight when a target is on a broad sill."""
    from g1nav.hl.gait import direction
    from g1nav.loop import _yaw

    start = q[:2].astype(float)
    for box in boxes:
        half = np.asarray(box["half_xy"])
        if not (0 < box["z_top"] <= 0.16 and half.min() >= 0.16):
            continue
        axes = direction(box["yaw"] + np.array([0.0, np.pi / 2]))
        if np.any(abs(axes @ (goal - box["center_xy"])) > half):
            continue
        if preview.progress(planner.model, planner.pd, q, gait, [goal], planner.deadline)[0]:
            return gait
        # The foot reference must continue past the desired pelvis position.
        # Test progress against the unmodified target at every control tick.
        normal = axes[half.argmin()]
        if normal @ (goal - start) < 0:
            normal = -normal
        for length in (0.63, 0.92):
            trial = lanes.sprint(
                start,
                _yaw(q[3:7]),
                boxes,
                np.array([goal + length * normal]),
                stride=0.268,
                duration=14,
                level=0.65,
                lean=0.31,
                rise=23,
                adaptive=True,
                pad_shift=0,
            )
            if (
                trial is not None
                and preview.progress(
                    planner.model, planner.pd, q, trial, [goal], planner.deadline, allow_steps=True
                )[0]
            ):
                return trial
    return gait
