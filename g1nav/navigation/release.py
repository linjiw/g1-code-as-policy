"""Find a wall-side knee motion only when ordinary brake release is blocked."""

import mujoco as mj
import numpy as np

from g1nav.hl.gait import smooth


def correction(x, side):
    # Two overlapping position pulses. Mirror hip roll/yaw and ankle
    # roll between legs. Leave the opposite support and both arms alone.
    t = np.arange(58)
    first = smooth((t - 1) / 9)
    window = np.column_stack((1 - first, first * (1 - smooth((t - 17) / 29))))
    delta = np.zeros((len(t), 29))
    leg = np.arange(6) + int(side < 0) * 6
    delta[:, leg] = window @ x.reshape(2, 6) * [1, side, side, 1, 1, side]
    return delta


def release(model, ctrl, state, gait, side):
    """Validate a two-phase correction at nominal and displaced joint states."""
    if not side or not getattr(gait, "launch", None) or min(gait.launch) < 90:
        return
    kp, kd, limit = ctrl.kp, ctrl.kd, ctrl.effort
    ghost = type(ctrl)(model, kp, kd)
    ghost.guard = 0.55 * side
    d = mj.MjData(model)
    walls = np.array([model.geom(i).name.startswith("obstacle_") for i in range(model.ngeom)])
    scale = np.tile([0.095, 0.115, 0.185, 0.07, 0.065, 0.115], 2)
    sigma = scale.copy()
    center = best = np.zeros(12)
    rng = np.random.default_rng(128)
    # Fixed disturbances for each solve, independent of benchmark noise.
    perturb = np.random.default_rng(127)
    dq = perturb.normal(size=(5, 29)) * 0.0045
    dv = perturb.normal(size=(5, 29)) * 0.052

    def survival(p=-1):
        mj.mj_resetData(model, d)
        d.qpos[:], d.qvel[:] = state.qpos, state.qvel
        if p >= 0:
            d.qpos[7:] += dq[p]
            d.qvel[6:] += dv[p]
        for i in range(85 if p < 0 else 49):
            u = ghost.control(d.qpos, d.qvel, gait, i)
            for j in range(4):
                d.ctrl[:] = np.clip(kp * (u - d.qpos[7:]), -limit, limit)
                mj.mj_step(model, d)
                if d.qpos[2] < 0.46 or (d.ncon and walls[d.contact.geom].any()):
                    return i + 0.25 * j
        return np.inf

    for _ in range(17):
        samples = center + sigma * rng.normal(size=(26, len(center)))
        samples[0] = best
        scores = []
        for x in samples:
            ghost.shift = correction(x, side)
            duration = survival()
            if np.isfinite(duration):
                scores.append(duration - 0.008 * ((x / scale) ** 2).sum())
                continue
            durations = [min(100, survival(j)) for j in range(len(dq))]
            if min(durations) == 100:
                ctrl.shift = ghost.shift
                ctrl.guard = ghost.guard
                return
            scores.append(13 + 0.1 * min(durations) + 0.035 * sum(durations))
        elite = samples[np.argsort(scores)[-5:]]
        best = elite[-1]
        center = 0.35 * best + 0.65 * elite.mean(0)
        sigma = 0.48 * sigma + 0.4 * elite.std(0) + 0.08 * scale


def unload_arm(model, q, v, brake, contract):
    """Withdraw a wrist already under load when the moving start is received.

    Project contact normals through the arm Jacobian. In a private simulation,
    compare short withdrawal pulses over the entire brake, including rebound.
    Keep the original target buffer if no pulse improves peak contact load.
    """
    d = mj.MjData(model)
    d.qpos[:], d.qvel[:] = q, v
    mj.mj_forward(model, d)
    if not d.ncon:
        return brake
    walls = np.array([model.geom(i).name.startswith("obstacle_") for i in range(model.ngeom)])
    joint = np.zeros(model.nv - 6)
    jac = np.empty((3, model.nv))
    for contact in d.contact:
        a, b = contact.geom
        if walls[a] == walls[b]:
            continue
        body = model.geom_bodyid[b if walls[a] else a]
        mj.mj_jac(model, d, jac, None, contact.pos, body)
        joint += (-1 if walls[b] else 1) * (contact.frame[:3] @ jac[:, 6:])
    joint[:15] = 0.0
    if np.max(abs(joint)) < 1e-5:
        return brake
    joint /= np.max(abs(joint))
    kp, limit = contract.KP_MJ, contract.EFFORT_MJ
    force = np.empty(6)

    def peak(sequence, ceiling):
        mj.mj_resetData(model, d)
        d.qpos[:], d.qvel[:] = q, v
        worst = 0.0
        for target in sequence:
            for _ in range(4):
                d.ctrl[:] = np.clip(kp * (target - d.qpos[7:]), -limit, limit)
                mj.mj_step(model, d)
                load = 0.0
                for i, contact in enumerate(d.contact):
                    if walls[contact.geom].any():
                        mj.mj_contactForce(model, d, i, force)
                        load += np.linalg.norm(force[:3])
                worst = max(worst, load)
                if worst >= ceiling:
                    return worst
        return worst

    best, result = peak(brake, np.inf), brake
    if best < 1.0:
        return result
    t = np.arange(len(brake))
    for width in (19, 27, 12, 32):
        pulse = np.clip(1 - abs(t - 9) / width, 0, 1)
        for size in (0.14, 0.23, 0.34, 0.48, 0.61, 0.08):
            trial = brake + size * pulse[:, None] * joint
            trial[0] = brake[0] + 0.8 * joint
            load = peak(trial, best)
            if load < best:
                best, result = load, trial
                if best < 1.0:
                    return result
    return result
