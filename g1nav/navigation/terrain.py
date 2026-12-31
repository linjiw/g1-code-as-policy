"""Adapters for local terrain specialists. No episode metadata enters selection."""

import numpy as np


def rubble(boxes):
    blocks = [b for b in boxes if b["z_top"] < 0.25]
    if (
        len(blocks) >= 3
        and max(max(b["half_xy"]) for b in blocks) < 0.38
        and all(b["z_top"] < 0.25 or b["z_top"] > 1.6 for b in boxes)
    ):
        return blocks
    return None


def steer_brake(tracker, q, v):
    """Forecast the TG robot's braking stance beside walls, without future noise.

    Compare the existing brake with two code-generated steering pulses from
    WBP's virtual corridor search. Only switch for contact or a large lean.
    """
    import mujoco as mj

    from g1nav.hl.gait import direction
    from g1nav.hl_rooms.route import Field
    from g1nav.loop import _yaw
    from g1nav.motion.skills import parameters

    tall = [b for b in tracker.boxes if b["z_top"] > 0.35 and b["z_bottom"] < 1.05]
    if not tall:
        return
    yaw = _yaw(q[3:7])
    points = q[:2] + np.outer(np.linspace(0, 0.70, 12), direction(yaw))
    if Field(tall).query(points)[0].min() > 0.63:
        return
    ctrl = tracker.ctrl
    model = ctrl.m
    d = mj.MjData(model)
    floor = model.geom("floor").id

    def predict(pulse):
        mj.mj_resetData(model, d)
        d.qpos[:], d.qvel[:] = q, v
        for u in pulse:
            for _ in range(4):
                d.ctrl[:] = np.clip(ctrl.kp * (u - d.qpos[7:]), -tracker.limits, tracker.limits)
                mj.mj_step(model, d)
                for pair in d.contact.geom:
                    if any(b != floor and model.geom_bodyid[b] == 0 for b in pair):
                        return np.inf, None
        return np.linalg.norm(d.qvel[:2]) + 0.15 * np.linalg.norm(d.qvel[3:6]), d.qpos.copy()

    nominal = tracker.brake
    score, _ = predict(tracker.brake)
    if score < 0.38:
        # A small residual speed can still be backwards. Avoid unloading
        # the heels before the first step in a crouch.
        if d.qvel[:2] @ direction(yaw) >= -0.045:
            return
        score += 0.4
    for sign in (1, -1):
        u = np.array(parameters(f"guard{sign}"))
        if sign == 1:
            u[:, 15:19] += np.interp(np.arange(len(u)), [21, 28, 33], [0, 1, 1])[:, None] * [
                0.38,
                -0.44,
                0.09,
                -0.30,
            ]
        cost, pose = predict(u)
        if cost + 0.05 < score:
            score = cost
            tracker.brake = u
            tracker.planner.arrival = pose

    if tracker.planner.arrival is not None:
        # A pulse that clears the wrist can leave the first stance too close
        # to the wall. Compare lateral clearance after releasing the brake.
        field = Field(tall)

        def room(q):
            return field.query(q[None, :2])[0].min()

        stronger = nominal + 1.30 * (tracker.brake - nominal)
        cost, pose = predict(stronger)
        if pose is not None and cost < 0.36 and room(pose) > room(tracker.planner.arrival) + 0.012:
            tracker.brake = stronger
            tracker.planner.arrival = pose
