"""Rapid heel-to-heel transfer on a smooth arc around a free-standing obstacle."""

import numpy as np
from scipy.interpolate import CubicSpline

from g1nav.hl.gait import Gait, direction, reference, smooth
from g1nav.hl.path import arc_length

PARAMS = (
    0.6548,
    -0.079,
    0.0433,
    0.0608,
    0.739,
    -0.176,
    -0.003,
    0.228,
    0.0064,
    -0.121,
    0.00267,
    0.28,
    0.596,
    0.33,
    0.113,
    -0.0085,
)
POWER = (
    0.64322,
    -0.10269,
    0.04126,
    0.06,
    0.65297,
    -0.21504,
    0.00076,
    0.11289,
    0.00119,
    -0.14726,
    0.00189,
    0.46084,
    1.95183,
    -0.01409,
    0.01252,
    -0.00834,
)
POWER_GAINS = (1.18607, 0.01, 0.10114, 0.08191, 0.09787)
# Keep the dynamics prediction during smooth parts of a sprint. A base
# odometry residual at touchdown can signal a missed contact transition.
SPRINT_GAINS = (1.0, 0.0, 0.0, 0.0, 0.0)


def sprint_feedback(residual, previous):
    """Blend joint and gyro feedback over a few ticks after unexpected slip."""
    strength = max(previous * 0.60, min(1.0, max(0.0, residual / 4e-5 - 1.0)))
    angle = 0.09 * strength
    return strength, (1.0, 0.0, angle, 0.75 * angle, 0.9 * angle)


def parabola(start, yaw, goal, box, pad):
    """Spread the heading change across the turn while clearing one obstacle tip."""
    center = np.asarray(box["center_xy"])
    side = direction(box["yaw"] + np.argmax(box["half_xy"]) * np.pi / 2)
    chord = goal - start
    length = np.linalg.norm(chord)
    if length < 1e-6:
        return None
    along = chord / length
    sideward = np.array([-along[1], along[0]])
    t = np.linspace(0, 1, 301)
    choices = []
    for sign in (-1, 1):
        tip = center + sign * (max(box["half_xy"]) + pad) * side
        f = (tip - start) @ along / length
        if not 0.18 < f < 0.82:
            continue
        height = (tip - start) @ sideward / (f * (1 - f))
        line = start + np.outer(t, chord) + np.outer(height * t * (1 - t), sideward)
        first = line[30] - start
        turn = abs((np.arctan2(first[1], first[0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
        choices.append((arc_length(line)[-1] + turn * 0.4, line))
    return min(choices, key=lambda item: item[0])[1] if choices else None


def ease_heading(gait, yaw, factor):
    """Rotate less in the air, preserving foot centers and the loaded contact."""
    feet, pose = gait.feet[0], gait.posture[0]
    feet[:, :, 3] = yaw + factor * (feet[:, :, 3] - yaw)
    pose[:, 2] = yaw + factor * (pose[:, 2] - yaw)
    gait.feet = reference(feet)
    gait.posture = reference(pose)


def arc(start, yaw, goal, box, pad):
    center = np.asarray(box["center_xy"])
    long_axis = box["yaw"] + np.argmax(box["half_xy"]) * np.pi / 2

    def option(sign):
        mid = center + sign * (max(box["half_xy"]) + pad) * direction(long_axis)
        line = np.array([start, mid, goal])
        s = arc_length(line)
        sample = CubicSpline(s, line, bc_type="natural")(np.linspace(0, s[-1], 301))
        first = sample[30] - start
        off = (np.arctan2(first[1], first[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        return arc_length(sample)[-1] + abs(off) * 0.4, sample

    return min(map(option, (-1, 1)), key=lambda r: r[0])[1]


# Optimized by elite selection with shared randomized initial headings and
# synthetic obstacle offsets. The tight turn uses less waist rotation.
TURN = (
    0.645599,
    -0.105288,
    0.043686,
    0.055952,
    0.616997,
    -0.226563,
    0.000386,
    0.117549,
    0.000844,
    -0.147401,
    0.001928,
    0.429077,
    2.063645,
    -0.123743,
    0.031785,
    -0.016,
)


DRIVE = (
    0.63965,
    -0.106824,
    0.041732,
    0.060114,
    0.699152,
    -0.227782,
    -0.000297,
    0.189176,
    0.001691,
    -0.15248,
    0.001878,
    0.42151,
    2.222235,
    -0.315772,
    -0.011897,
    -0.013439,
)


def options(start, yaw, goal, box, tight, pace, standing=False):
    if standing:
        # A stationary start needs more time to load the first stance foot.
        # Try both a late apex and a broader, distributed heading change.
        for path, pad, stride, profile, lead, scale in (
            (arc, 0.20, 0.445, POWER, 19, 0.91),
            (parabola, 0.21, 0.412, TURN, 15, 0.88),
            (arc, 0.21, 0.422, POWER, 15, 0.93),
            (parabola, 0.20, 0.420, POWER, 17, 0.79),
        ):
            line = path(start, yaw, goal, box, pad)
            if line is None:
                continue
            g = sprint(line, yaw, stride, 13, profile, lead, boost=True, fast=True, short=tight)
            ease_heading(g, yaw, scale)
            yield g
        yield sprint(arc(start, yaw, goal, box, 0.31), yaw)
        return

    if not tight and np.linalg.norm(goal - start) > 6.32:
        # Leave room to complete the first transfer. Increase stride at
        # speed only if the heading-dependent step limit permits it.
        for pad, stride, ramp, shape, lead in [
            (0.20, 0.475, 0.044, DRIVE, 12),
            (0.20, 0.475, 0.024, DRIVE, 12),
            (0.20, 0.471, 0.022, POWER, 12),
            (0.19, 0.464, 0.028, POWER, 11),
            (0.175, 0.469, 0.023, DRIVE, 13),
        ]:
            line = arc(start, yaw, goal, box, pad)
            yield sprint(line, yaw, stride, 13, shape, lead, boost=True, fast=True, ramp=ramp)
    if not tight:
        line = arc(start, yaw, goal, box, 0.2)
        fast = pace > 1.83
        if pace < 1.41:
            yield sprint(line, yaw, 0.454, 13, POWER, 13, boost=True, ramp=0.024)
            yield sprint(line, yaw, 0.436, 13, POWER, 13, boost=True, ramp=0.018)
            yield sprint(arc(start, yaw, goal, box, 0.29), yaw)
        else:
            yield sprint(
                line,
                yaw,
                0.466 if pace > 1.56 else 0.438,
                13,
                POWER,
                11 if fast else 13,
                boost=True,
                fast=fast,
                ramp=0.012 if fast else 0.0,
            )
            for pad, lead, stride in [(0.17, 13, 0.465), (0.22, 12, 0.46), (0.155, 12, 0.452)]:
                yield sprint(
                    arc(start, yaw, goal, box, pad), yaw, stride, 13, POWER, lead, boost=True, fast=fast
                )
        return

    for pad, stride, scale, lead in [
        (0.172, 0.420, 0.869454, 12),
        (0.16, 0.405, 0.84, 12),
        (0.19, 0.414, 0.92, 11),
        (0.16, 0.430, 0.83, 13),
        (0.21, 0.40, 0.87, 11),
        (0.15, 0.416, 1.0, 12),
    ]:
        line = parabola(start, yaw, goal, box, pad)
        if line is None:
            break
        g = sprint(line, yaw, stride, 13, TURN, lead, boost=True, fast=True, short=True)
        ease_heading(g, yaw, scale)
        yield g
    for pad, stride, lead in [
        (0.20, 0.466, 11),
        (0.16, 0.425, 12),
        (0.225, 0.412, 12),
        (0.18, 0.445, 13),
        (0.19, 0.389, 12),
    ]:
        yield sprint(
            arc(start, yaw, goal, box, pad), yaw, stride, 13, POWER, lead, boost=True, fast=True, short=tight
        )


def launch(start, yaw, goal, box, deadline, braking):
    """Use curvature to trade off yaw authority and straight-line acceleration."""
    if deadline <= 10.5:
        line = arc(start, yaw, goal, box, 0.2)
        length = arc_length(line)[-1]
        delta = line[23] - start
        turn = abs((np.arctan2(*delta[::-1]) - yaw + np.pi) % (2 * np.pi) - np.pi)
        pace = length / max(1.0, deadline - 1.45 - 0.65 * max(0, turn - 0.33))
        if pace >= 1.41 or length > 6.4:
            tight = np.linalg.norm(goal - start) < 5.05
            intent = (start, yaw, goal, box, tight, pace, not braking)
            g = next(options(*intent))
            g.bend = intent
            # Launch from rest as soon as the fixed ten-tick plan delay ends.
            g.release = 24 if braking else 10
            return g
    return sprint(arc(start, yaw, goal, box, 0.31), yaw)


def sprint(
    line, yaw, stride=0.414, n=13, r=PARAMS, lead=12, *, boost=False, fast=False, short=False, ramp=0.0
):
    h, pitch, width, lift, shape, waist, amp, lag, bias, phase, ankle, trunk, pumps, advance, lean, roll = r
    if boost:
        # The pelvis trails the last foot at speed. Extend the stance reference
        # along the exit tangent without moving the commanded goal.
        end = line[-1] - line[-6]
        line = np.vstack([line, line[-1] + (0.18 if short else 0.39) * end / max(1e-8, np.linalg.norm(end))])
    turn = 0.32 if boost else 0.275
    step_limit, penalty = (0.502, 0.75) if boost else (0.434, 0.76)
    s = arc_length(line)

    def at(x):
        return np.array([np.interp(x, s, coord) for coord in line.T])

    x = 0
    theta = yaw
    steps = []

    def place(x, dur, ds):
        foot = at(x) + (-1) ** len(steps) * width * direction(theta + np.pi / 2)
        steps.append((np.r_[foot, 0.0, theta], dur, ds, lift))

    launch = 0
    while s[-1] - x > 0.001:
        dx, dy = at(x + 0.52) - at(x - 0.13)
        bend = (np.arctan2(dy, dx) - theta + np.pi) % (2 * np.pi) - np.pi
        theta += np.clip(bend, -turn, turn)
        if abs(bend) > 0.51:
            place(x, 11 if boost else 12, 1 if boost else 2)
            launch += 1
            continue
        # Open the step limit only after two metres of acceleration. The
        # curvature penalty still shortens the stride on direction changes.
        extension = 0.017 * smooth((x - 2.65) / 0.85) if ramp > 0.025 and stride > 0.47 else 0
        distance = min(
            (0.22 if fast else 0.21) + (len(steps) - launch) * (0.071 if fast else 0.065),
            stride + ramp * smooth((x - 2.55) / 1.05),
            max(0.295, step_limit + extension - penalty * abs(bend)),
        )
        remain = s[-1] - x
        x += remain / max(1, np.ceil(remain / distance - 0.035)) if remain < 2.95 * distance else distance
        place(x, n + 2 * (distance < 0.27), int(distance < 0.27))
    place(x, 15, 2)
    g = Gait(line[0], yaw, steps, h, pitch, waist)
    g.compact = True
    f = g.feet[0]
    k = 55
    clock = np.zeros(len(f))
    for j, (tar, dur, ds, rise) in enumerate(steps):
        m = dur - ds
        u = np.arange(m) / m
        sl = f[k : k + m, j % 2]
        ori = sl[0].copy()
        w = np.where(u <= 0.5, 2 * u * u, 1 - 2 * (1 - u) ** 2)
        w += shape * (u * u * (3 - 2 * u) - w) + phase * (4 * u * (1 - u)) ** 2
        sl[:, :2] = ori[:2] + np.outer(w, tar[:2] - ori[:2])
        clock[k : k + dur] = (np.arange(dur) + ds * 0.5 - lag) / dur
        k += dur
    from scipy.ndimage import gaussian_filter1d

    a = g.posture[0]
    a[:, 2] = gaussian_filter1d(a[:, 2], 8)
    time = np.arange(len(a))
    w = smooth((time - 52) / 34) * (1 - smooth((time - k + 23) / 34))
    a[:, 0] += amp * w * np.cos(2 * np.pi * clock) * 0.5
    g.dcm += w[:, None] * direction(a[:, 2]) * bias
    g.dcm += w[:, None] * direction(a[:, 2] + np.pi / 2) * (g.loads[:, 0] * 2 - 1)[:, None] * ankle
    cut = 55 - lead
    a = a[cut:].copy()
    a[:lead, 0] = 0.699 + (h - 0.699) * smooth(np.arange(lead) / lead)
    a[:lead, 1] = pitch * smooth(np.arange(lead) / lead)
    a[:lead, 3] = -0.304 + (waist + 0.304) * smooth(np.arange(lead) / lead)
    g.posture = reference(a)
    g.feet = reference(f[cut:])
    for key in ("loads", "zmp", "dcm", "omega", "moving"):
        setattr(g, key, getattr(g, key)[cut:])
    # Opposite arm swing and waist rotation absorb the yaw impulse from the moving leg.
    theta = a[:, 2]
    gap = g.feet[0][:, 0, :2] - g.feet[0][:, 1, :2]
    swing = gaussian_filter1d(np.sum(gap * direction(theta), axis=1), 2)
    ticks = np.arange(len(swing))
    swing = np.interp(ticks + advance, ticks, swing)
    arms = np.zeros((len(a), 17))
    arms[:, 0] = trunk * swing
    arms[:, 1] = roll * swing
    arms[:, 3] = pumps * swing
    arms[:, 10] = -pumps * swing
    a[:, 2] += lean * swing
    g.posture = reference(a)
    pose, rate, deriv = reference(arms)
    g.counter = 400 * pose + 32 * rate + deriv
    return g


def check_turn(tracker, gait):
    """Choose a turn by predicted torso tracking and terminal precision.

    Integrate only the controller's filtered state. This prediction has
    no access to future measurements, the scoring loop or the noise seed.
    """
    import mujoco as mj

    from g1nav.hl_nav.policy import Balance

    ctrl = tracker.ctrl
    m = ctrl.m
    d = mj.MjData(m)
    horizon = round(tracker.planner.deadline / 0.02) - tracker.tick
    obstacles = np.array([m.geom(i).name.startswith("obstacle_") for i in range(m.ngeom)])
    goal = gait.bend[2]

    def cost(g):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = tracker.pred.qpos, tracker.pred.qvel
        ghost = Balance(m, ctrl.kp, ctrl.kd)
        ghost.near, ghost.arms, ghost.guarded = ctrl.near.copy(), ctrl.arms.copy(), 0
        worst = 0
        q, v = d.qpos, d.qvel
        for k in range(min(len(g.loads) - 1, horizon)):
            u = ghost.control(q, v, g, k)
            for _ in range(4):
                torque = ctrl.kp * (u - q[7:]) - ctrl.kd * v[6:]
                d.ctrl[:] = np.clip(torque, -ctrl.effort, ctrl.effort)
                mj.mj_step(m, d)
                if d.ncon and obstacles[d.contact.geom].any():
                    return 5.0
            roll = 2 * (q[3] * q[4] + q[5] * q[6])
            pitch = 2 * (q[3] * q[5] - q[4] * q[6])
            pos = g.posture[0][k]
            err = abs(roll) + abs(pitch - pos[1]) * 0.45 + abs(q[2] - pos[0]) * 2.5
            if k > 30:
                worst = max(worst, err)
            if worst > 0.54:
                return 4.0 - k / horizon
            if np.linalg.norm(q[:2] - goal) < 0.212 and np.linalg.norm(v[:2]) < 1.95:
                return worst + 0.045 * (k / horizon)
        return worst + np.linalg.norm(q[:2] - goal) + 0.25

    best = cost(gait)
    candidates = options(*gait.bend)
    if best < 0.137:
        return
    next(candidates)
    for candidate in candidates:
        score = cost(candidate)
        if score < best:
            best = score
            gait.__dict__.update(candidate.__dict__)
            if best < 0.132:
                break
