"""Short range contact prediction re-anchored to current proprioception."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from g1nav.hl.gait import direction, reference, smooth
from g1nav.hl_clean.schedule import adjust

from .library import recovery


def watch(model, ctrl, state, gait, tick, implicit=False):
    """Try bounded landing shifts at double support. Never move a planted foot."""
    rubble = getattr(gait, "rubble", False)
    if not (rubble or hasattr(gait, "risk")) or tick < 45 or tick + 65 >= len(gait.loads):
        return
    if tick < getattr(gait, "review", 0) or gait.moving[tick].any():
        return
    if not rubble and not ((tick <= gait.risk) & (gait.risk < tick + 168)).any():
        gait.review = tick + 20
        return
    gait.review = tick + (78 if rubble else 101)
    c = SimpleNamespace(KP_MJ=ctrl.kp, KD_MJ=ctrl.kd, EFFORT_MJ=ctrl.effort, explicit=not implicit)
    if not implicit:
        c.near, c.arms = ctrl.near, ctrl.arms

    def predict(g):
        return recovery.forecast(model, c, state, g, begin=tick, horizon=186)

    hit = predict(gait)
    if np.isinf(hit.tick):
        return
    if hit.link == "balance":
        recover_posture(gait, tick, predict)
        return
    if hit.foot < 0:
        avoid_body(gait, hit, tick, predict)
        return
    j = hit.foot
    window = recovery.swing_window(gait, j, hit.tick)
    if window is None:
        return
    swings = gait.moving[:, j].cumsum()
    window *= smooth((swings - swings[tick]) / 13)
    if window[hit.tick] < 0.3:
        return
    along = direction(gait.posture[0][hit.tick, 2])
    side = along[::-1] * [-1, 1]
    axis = hit.normal / np.linalg.norm(hit.normal) if np.linalg.norm(hit.normal) > 0.2 else side
    best = hit.tick
    improved = None
    for diff in [
        0.032 * axis,
        0.056 * axis,
        0.038 * side,
        -0.038 * side,
        0.045 * along,
        -0.045 * along,
        0.088 * axis,
        -0.088 * axis,
    ]:
        change = np.zeros_like(gait.feet[0][:, :, :2])
        change[:, j] = np.outer(window, diff)
        other = deepcopy(gait)
        adjust(other, change)
        event = predict(other)
        if event.tick > best:
            improved, best = other, event.tick
            if np.isinf(best):
                break
    if best > hit.tick + 16:
        gait.__dict__.update(improved.__dict__)
        gait.review = tick + 21
        return
    avoid_body(gait, hit, tick, predict)


def avoid_body(gait, hit, tick, predict):
    """Translate a corridor of future steps, rising and tapering in swing time."""
    k = int(hit.tick)
    axis = hit.normal
    if axis is None or np.linalg.norm(axis) < 0.3:
        return
    axis = axis / np.linalg.norm(axis)
    swings = gait.moving.cumsum(0)
    w = smooth((swings - swings[tick]) / 18) * (1 - smooth((swings - swings[k] - 7) / 36))
    if w[k].max() < 0.25:
        return
    best = hit.tick
    improved = None
    for span in (0.062, 0.105, 0.036, 0.145, 0.184):
        candidate = deepcopy(gait)
        adjust(candidate, w[:, :, None] * axis * span)
        event = predict(candidate)
        if event.tick > best:
            best = event.tick
            improved = candidate
            if np.isinf(best):
                break
    if best > hit.tick + 12:
        gait.__dict__.update(improved.__dict__)
        gait.review = tick + 20


def risk_intervals(g, boxes):
    """Check forecasts around tight walls, low lintels and inaccessible goal centers."""
    from g1nav.hl_rooms.route import Field

    if not boxes or not hasattr(g, "feet"):
        return
    field = Field(boxes)
    xy = g.feet[0][::10, :, :2].mean(1)
    dist, _ = field.query(xy)
    gap = dist[:, field.solid].min(1, initial=5.0)
    low = dist[:, (~field.solid) & (field.bottom < 1.16)].min(1, initial=5.0)
    risk = (gap < 0.315) | (low < 0.59)
    if risk.any():
        g.risk = 10 * np.flatnonzero(risk)


def recover_posture(gait, tick, predict):
    # Smooth changes on a finite window, restoring the previous height under
    # the crossbar. Leave preplanned launch and landing pulses untouched.
    t = np.arange(len(gait.loads)) - tick
    w = smooth(t / 28) * (1 - smooth((t - 59) / 37))
    for dz, dp in [(0.027, -0.055), (-0.024, 0.035), (0.042, -0.032), (-0.045, 0.052), (0.0, -0.085)]:
        other = deepcopy(gait)
        pose = other.posture[0]
        pose[:, [0, 1, 3]] += w[:, None] * np.array([dz, dp, dp * 0.8])
        other.posture = reference(pose)
        if np.isinf(predict(other).tick):
            gait.__dict__.update(other.__dict__)
            return
