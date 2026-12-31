"""Online landing correction for implicit-damping G1. Keep the flat controller on level ground."""

import numpy as np

from g1nav.hl_rooms.brake import BRAKE

from . import inertial
from .clearance import watch
from .guard import LandingBalance, protect_entry, wall
from .library import control, recovery
from .rangefinder import Rangefinder
from .release import release, unload_arm
from .stones import traverse
from .terrain import rubble


class FlightBalance(LandingBalance):
    """Keep the full state observer active through impact and recheck risky flights."""

    def control(self, q, v, gait, tick):
        # The regular shooting controller updates at takeoff and on ticks
        # 12 and 22. A large discrepancy near the apex leaves very little
        # time to correct the feet before impact. Recheck two ticks earlier.
        flights = getattr(gait, "launch", {})
        if tick - 20 in flights:
            self.check_landing(q, v, *flights[tick - 20], 20)
        # The next takeoff in a sequence starts from a recovered stance.
        # Reassess the residual after the last nominal correction, while
        # there is still time to change the touchdown attitude.
        if tick - 24 in flights and tick - 24 > min(flights):
            self.check_landing(q, v, *flights[tick - 24], 24)
        u = super().control(q, v, gait, tick)
        if hasattr(self, "shift") and 0 <= tick < len(self.shift):
            return u + self.shift[tick]
        return u

    def check_landing(self, q, v, start, yaw, phase):
        from g1nav.motion.skills.preview import batch, project, score, tune

        state = project(self.m, q, v, start, yaw)
        baseline = score(batch(self.m, state, self.impulse[None, phase:]))[0]
        threshold, acceptance = (10.0, 0.90) if phase == 20 else (1.65, 0.93)
        if baseline > threshold:
            candidate = tune(self.m, q, v, self.impulse, start, yaw, phase)
            cost = score(batch(self.m, state, candidate[None]))[0]
            if np.isfinite(cost) and cost < acceptance * baseline:
                self.impulse[phase:] = candidate


class Crossings(control.TwinTracker):
    def __init__(self, model, contract, boxes):
        super().__init__(model, contract, boxes)
        self.rig = Rangefinder(model)
        self.scene = model

    def reset(self, q, v):
        super().reset(q, v)
        self.ctrl = FlightBalance(self.m, self.c.KP_MJ, self.c.KD_MJ)
        self.ctrl.effort = self.c.EFFORT_MJ
        self.ctrl.guard = wall(q, self.boxes)
        self.tight_entry = bool(self.ctrl.guard)
        self.rig.frames = 0
        self.clouds = []
        brake = unload_arm(self.scene, q, v, self.brake, self.c)
        self.use_odometry = brake is not self.brake or rubble(self.boxes) is not None
        self.brake = brake

    def act(self, feed, q, v, noise):
        return self.step((feed, noise), q, v)

    def step(self, packet, q, v):
        if self.tick % 15 == 0:
            points = self.rig.observe(q).world()
            self.clouds.append(points[(points[:, 2] > 0.02) & (points[:, 2] < 0.25)])
            self.clouds = self.clouds[-4:]
        tick = self.tick - len(BRAKE)
        # Match the guarded entry forecast through the first steps. Resume
        # full inertial and encoder feedback in time for the first flight.
        if self.use_odometry or (self.tight_entry and 0 <= tick < 122):
            return self.follow_supports(q, tick)
        if getattr(self.g, "launch", None):
            # The original landing feedback monitors the final walk. A double
            # sill also needs it between the two flights.
            for offset, walk in self.g.parts[1:-1]:
                t = tick - offset
                if (
                    hasattr(walk, "moving")
                    and 2 <= t < min(146, len(walk.loads))
                    and (t in (26, 53) or (walk.moving[t - 2].any() and not walk.moving[t - 1].any()))
                ):
                    self.catch_drift(walk, t)
        watch(self.scene, self.ctrl, self.pred, self.g, tick, True)
        return super().act(packet[0], q, v, packet[1])

    def follow_supports(self, q, tick):
        """Use a single observer from the brake through the last narrow support."""
        d = self.pred
        inertial.correct(d, q[:7].astype(np.float32).astype(float), 0.94)
        if tick < 0:
            target = self.brake[self.tick]
        else:
            if self.g is None:
                self.plan(d)
            watch(self.scene, self.ctrl, d, self.g, tick, True)
            target = self.ctrl.control(d.qpos, d.qvel, self.g, tick)
        return inertial.predict(self, target, self.c.EFFORT_MJ)

    def plan(self, d):
        # Only register an edge when several returns agree on an exposed face.
        points = np.vstack(self.clouds)
        corrected = []
        for b in self.boxes:
            if 0 < b["z_top"] < 0.25 and max(b["half_xy"]) > 0.4:
                axis = b["yaw"] + np.argmin(b["half_xy"]) * np.pi / 2
                normal = np.array([np.cos(axis), np.sin(axis)])
                if (b["center_xy"] - d.qpos[:2]) @ normal < 0:
                    normal = -normal
                diff = points[:, :2] - b["center_xy"]
                residual = diff @ normal + min(b["half_xy"])
                band = (
                    (abs(diff @ [-normal[1], normal[0]]) < max(b["half_xy"]))
                    & (points[:, 2] < b["z_top"] - 0.005)
                    & (abs(residual) < 0.032)
                )
                if band.sum() >= 6 and residual[band].std() < 0.006:
                    shift = np.clip(np.median(residual[band]), -0.02, 0.02)
                    if abs(shift) > 0.002:
                        b = dict(b, center_xy=(b["center_xy"] + shift * normal).tolist())
            corrected.append(b)
        self.boxes = corrected
        super().plan(d)
        if rubble(self.boxes) is not None:
            padded = recovery.clearance_model(self.scene, self.boxes)
            hit = recovery.forecast(padded, self.c, d, self.g)
            if np.isfinite(hit.tick):
                candidate = traverse(self, self.scene, d, self.goal, self.yaw, self.planner.deadline)
                if candidate is not None:
                    self.g = candidate
        side = np.sign(self.ctrl.guard)
        limit = protect_entry(self.scene, self.ctrl, d, self.g)
        if limit is not None and limit < 15:
            release(self.scene, self.ctrl, d, self.g, side)
