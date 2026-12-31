"""Closed-loop simulation with a fixed ten-tick delivery delay and four physics substeps."""

import math
from dataclasses import asdict, dataclass

import numpy as np

from .hl.gait import DT
from .loop import tilt_of
from .navigation.policy import Stack
from .plant import Plant, flow_boxes
from .route import PLAY_ROUTE, CostRoute


@dataclass(frozen=True)
class Outcome:
    status: str
    goals_reached: int
    goals_total: int
    seconds: float
    distance_m: float
    peak_1s_mps: float
    peak_point_n: float
    peak_pair_n: float
    scans: int
    motions: tuple[str, ...]
    final_xy: tuple[float, float]

    @property
    def reached(self):
        return self.status == "reached"

    @property
    def clean_point(self):
        return self.reached and self.peak_point_n <= 15.0

    def as_dict(self):
        return dict(asdict(self), reached=self.reached, clean_point=self.clean_point)


class Simulation:
    """One controller and one independent physics state for the whole mission."""

    def __init__(self, scene, *, seed=0, speed=0.9, mode="both"):
        self.scene = scene
        self.seed = seed
        self.goals = np.asarray(scene["goals"], dtype=float)
        if (
            self.goals.ndim != 2
            or self.goals.shape[1] != 2
            or not len(self.goals)
            or not np.isfinite(self.goals).all()
        ):
            raise ValueError("goals must be a nonempty list of finite xy pairs")
        self.deadline = float(scene.get("deadline_s", 30))
        if not math.isfinite(self.deadline) or self.deadline <= 0:
            raise ValueError("deadline_s must be positive")
        self.boxes = flow_boxes(scene.get("boxes", []))
        self.policy = Stack(self.boxes, self.deadline, speed, mode)
        self.plant = Plant(self.policy.robot_dir, self.boxes)
        self.tracker = self.policy.make_tracker()

    def run(self, on_step=None):
        """Call on_step(simulation, tick, goal) after each 20 ms step if provided."""
        tracker, plant, planner = self.tracker, self.plant, self.policy.planner
        plant.reset(self.scene["start"])
        planner.reset(self.seed, delay=False)
        tracker.reset(plant.data.qpos.copy())
        tracker.set_noise(self.seed, 1)
        active = None
        tick = epoch = 0
        stop = self.scene.get("stop_at_goals", False)
        max_speed, min_ticks = (0.1, 50) if stop else (2.0, 5)
        peaks = [0.0, 0.0]
        path = [plant.measure()["qpos"][:2].copy()]
        motions = []
        reached = 0
        for goal in self.goals:
            route = CostRoute(path[-1], goal, self.boxes, **PLAY_ROUTE)
            held = 0
            requested = due = tick
            status = "timeout"
            for _ in range(math.ceil(self.deadline / DT - 1e-9)):
                q = plant.measure()["qpos"]
                if tick == due:
                    route.refresh(q[:2], tick * DT)
                    pending = planner.plan(q[None, :], self.boxes, route)["gait"]
                    motions.append(planner.motion)
                    requested = tick
                    due = tick + max(11, len(pending.loads))
                if tick == requested + 10:
                    active = pending
                    epoch = tick
                packet = (active, tick - epoch, q[:7].astype(np.float64))
                target = tracker.step(packet, plant.data.qpos.copy(), plant.data.qvel.copy())
                cap = plant.step(target)
                tick += 1
                post = plant.measure()
                path.append(post["qpos"][:2].copy())
                force = np.linalg.norm(cap["contact_forces"], axis=-1).max(initial=0.0)
                peaks = [max(peaks[0], float(cap["point_force_n"])), max(peaks[1], float(force))]
                if on_step is not None:
                    on_step(self, tick, goal)
                if (
                    cap["reset"]
                    or not plant.finite()
                    or cap["positions"][:, 2].min() < 0.38
                    or any(tilt_of(quat) > 0.8 for quat in cap["quaternions"])
                ):
                    status = "fall"
                    break
                if force > 5.0:
                    status = "collision"
                    break
                distance = np.linalg.norm(path[-1] - goal)
                speed = np.linalg.norm(post["root_linear_velocity_w"][:2])
                held = held + 1 if distance <= 0.4 and speed <= max_speed else 0
                if held >= min_ticks:
                    status = "reached"
                    reached += 1
                    break
            if status != "reached":
                break
        path = np.asarray(path, dtype=float)
        windows = np.linalg.norm(path[50:] - path[:-50], axis=1)
        return Outcome(
            status,
            reached,
            len(self.goals),
            tick * DT,
            float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            float(windows.max(initial=0.0)),
            *peaks,
            tracker.rig.frames,
            tuple(motions),
            tuple(path[-1]),
        )
