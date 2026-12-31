"""Procedural examples. No recorded poses, benchmark files or learned weights."""

import numpy as np

SCENES = ("slalom", "beam", "threshold", "turn", "tour", "rubble")


def box(x, y, hx, hy, top=1.8, bottom=0.0, yaw=0.0):
    return dict(center_xy=[x, y], half_xy=[hx, hy], yaw=yaw, z_bottom=bottom, z_top=top)


def generate(name, seed):
    """Draw start, goal, yaw and layout before running the controller."""
    rng = np.random.default_rng(seed)

    def offset():
        return float(rng.uniform(-0.1, 0.1))

    start = [offset(), offset()]
    yaw = offset()
    end = [5.5 + offset(), offset()]
    goals = [end]
    deadline = 30.0
    if name == "slalom":
        obstacles = [
            box(1.7 + offset(), 0.58 + offset(), 0.15, 0.74),
            box(3.75 + offset(), -0.6 + offset(), 0.15, 0.78),
        ]
    elif name == "beam":
        obstacles = [box(2.8 + offset(), 0, 0.28, 2.6, 1.55, 1.0 + offset())]
    elif name == "threshold":
        obstacles = [box(2.6 + offset(), 0, 0.07, 1.8, 0.12)]
    elif name == "turn":
        end[0] = 4.55 + offset()
        obstacles = [box(2.5 + offset(), offset(), 0.12, 0.62, 0.12)]
        deadline = 4.48
    elif name == "tour":
        obstacles = [box(2.6, 1.6, 0.12, 1.0), box(2.6, -1.6, 0.12, 1.0), box(4.0, 0, 0.2, 1.5, 1.6, 1.1)]
        goals = [end, [1.25 + offset(), 1.15 + offset()], [5.1 + offset(), -0.8 + offset()]]
    elif name == "rubble":
        obstacles = [
            box(1.6 + 0.72 * i + offset(), 0.21 * j + offset(), 0.12, 0.09, 0.12 + 0.04 * j, yaw=offset())
            for i in range(4)
            for j in (-1, 1)
        ]
    else:
        raise ValueError(name)
    return dict(
        start=dict(xy=start, yaw=yaw),
        boxes=obstacles,
        goals=goals,
        deadline_s=deadline,
        stop_at_goals=name == "tour",
    )
