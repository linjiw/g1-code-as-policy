"""MuJoCo G1 simulation with explicit joint PD control at each substep."""

import json
import math
from pathlib import Path

import numpy as np

BODIES = ("deploy", "lab-firm")


def load_component():
    return json.loads(Path(__file__).with_name("actuation.json").read_text())


def quat_matrix(q):
    """sim.scene.quat_matrix (wxyz, normalised in float64)."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def flow_boxes(boxes):
    """Boxes exactly as the planner and the plant take them (flow_boxes): other keys are dropped."""
    out = []
    for b in boxes:
        out.append(
            {
                "center_xy": [float(b["center_xy"][0]), float(b["center_xy"][1])],
                "half_xy": [float(b["half_xy"][0]), float(b["half_xy"][1])],
                "yaw": float(b.get("yaw", 0.0)),
                "z_bottom": float(b.get("z_bottom", 0.0)),
                "z_top": float(b["z_top"]),
            }
        )
    return out


def build_model(comp, robot_dir, boxes=(), friction=None, body="deploy"):
    """Compile a G1 and static boxes for explicit or implicit damping."""
    import mujoco

    if body not in BODIES:
        raise KeyError(f"unknown body {body!r}; known: {BODIES}")
    spec = mujoco.MjSpec.from_file(str(Path(robot_dir) / comp["mjcf"]))
    sc = comp["scene"]
    for g in spec.geoms:  # augment_spec: the head shell stays colliding but leaves the lidar's ray mask
        if g.meshname in sc["lidar_transparent_meshes"] and g.contype:
            g.group = sc["lidar_group"]
    for i, b in enumerate(boxes):
        h = 0.5 * (b["z_top"] - b["z_bottom"])
        yaw = float(b["yaw"])
        g = spec.worldbody.add_geom()
        g.name = f"{sc['obstacle_geom_prefix']}{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [b["half_xy"][0], b["half_xy"][1], h]
        g.pos = [b["center_xy"][0], b["center_xy"][1], b["z_bottom"] + h]
        g.quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        g.rgba = sc["rgba_overhead"] if b["z_bottom"] >= sc["overhead_z_bottom_m"] else sc["rgba_ground"]
    model = spec.compile()
    model.opt.timestep = comp["sim_dt"]
    joints = [
        model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    if tuple(joints) != tuple(comp["joint_names"]):
        raise ValueError(f"MJCF joint order differs from the component: {joints}")
    model.dof_armature[6:] = np.asarray(comp["armature"], dtype=np.float64)
    if body == "lab-firm":
        bd = comp["bodies"]["lab-firm"]
        model.dof_damping[6:] = bd["implicit_damping"] * np.asarray(comp["pd"]["kd"], dtype=np.float64)
    if friction is not None:
        model.geom_friction[:, 0] = friction
    if body == "lab-firm":  # _apply_grip, after the friction override
        grip = comp["bodies"]["lab-firm"]["grip"]
        model.opt.cone = (
            mujoco.mjtCone.mjCONE_ELLIPTIC if grip["cone"] == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
        )
        model.opt.impratio = float(grip["impratio"])
        model.opt.noslip_iterations = int(grip["noslip"])
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        feet = [
            g
            for g in range(model.ngeom)
            if "ankle_roll" in model.body(model.geom_bodyid[g]).name
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        if floor < 0 or not feet:
            raise ValueError("no floor or no foot contact geoms in the plant model")
        if int(grip.get("condim", 3)) >= 4:
            for g in feet + [floor]:
                model.geom_condim[g] = int(grip["condim"])
                model.geom_friction[g, 1] = float(grip.get("torsional", 0.02))
    return model


def stand_start(xy=(0.0, 0.0), yaw=0.0, comp=None, height=None, q=None):
    """Standing (root state, joint positions, joint velocities) in float32."""
    height = comp["start"]["stand_height_m"] if height is None else height
    q = np.asarray(comp["default_pose"] if q is None else q, dtype=np.float64)
    pos = np.array([xy[0], xy[1], height])
    quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    root13 = np.concatenate([pos, quat, np.zeros(3), np.zeros(3)]).astype(np.float32)
    return root13, q.astype(np.float32), np.zeros(29, dtype=np.float32)


def contact_force_matrix(model, data, robot_body_row, obstacle_col, n_rows, n_cols):
    """mj_plant.contact_force_matrix: (n_rows, n_cols, 3) world normal-force vectors on each robot body from each box,
    summed over the pair's contact points (force on geom2 = +f n, on geom1 = -f n)."""
    import mujoco

    out = np.zeros((n_rows, n_cols, 3), dtype=np.float64)
    if n_cols == 0 or data.ncon == 0:
        return out
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        j1, j2 = obstacle_col.get(g1), obstacle_col.get(g2)
        if j1 is None and j2 is None:
            continue
        if j1 is not None and j2 is None:
            b, j, sign = robot_body_row[int(model.geom_bodyid[g2])], j1, 1.0
        elif j2 is not None and j1 is None:
            b, j, sign = robot_body_row[int(model.geom_bodyid[g1])], j2, -1.0
        else:
            continue
        if b < 0:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        out[b, j] += sign * f6[0] * np.asarray(c.frame[:3])
    return out


class Plant:
    """One world: the G1 + static boxes. `reset(start)`, then per 50 Hz tick `measure()` and `step(q_target)`."""

    def __init__(self, robot_dir, boxes, friction=None, body="deploy"):
        import mujoco

        moving = [i for i, b in enumerate(boxes) if np.any(np.asarray(b.get("velocity_xy", [0.0, 0.0])) != 0)]
        if moving:
            raise ValueError(
                f"boxes {moving} have a non-zero velocity_xy; only static obstacles are supported"
            )
        self.mujoco = mujoco
        self.robot_dir = Path(robot_dir)
        self.comp = comp = load_component()
        self.body = body
        self.boxes = flow_boxes(boxes)
        self.model = m = build_model(comp, robot_dir, self.boxes, friction, body)
        self.data = mujoco.MjData(m)
        self.kp = np.asarray(comp["pd"]["kp"], dtype=np.float64)
        kd = np.asarray(comp["pd"]["kd"], dtype=np.float64)
        f = comp["bodies"]["lab-firm"]["implicit_damping"] if body == "lab-firm" else 0.0
        self.kd_explicit = kd if body == "deploy" else (1.0 - f) * kd
        self.effort = np.asarray(comp["pd"]["effort_limit"], dtype=np.float64)
        self.decimation = int(comp["decimation"])
        self.sim_dt = float(comp["sim_dt"])
        sc = comp["scene"]
        # SceneIndex: robot bodies are the pelvis subtree
        pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        robot_body = np.zeros(m.nbody, dtype=bool)
        for b in range(m.nbody):
            r = b
            while r != 0 and r != pelvis:
                r = m.body_parentid[r]
            robot_body[b] = r == pelvis
        self.robot_geom = robot_body[m.geom_bodyid]
        self.foot_spheres = np.array(
            [
                g
                for g in range(m.ngeom)
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and self.robot_geom[g]
            ],
            dtype=int,
        )
        self.body_names = list(comp["body_names"])
        mj_bodies = [m.body(i).name for i in range(m.nbody)]
        if set(mj_bodies) - {"world"} != set(self.body_names):
            raise ValueError("MuJoCo robot bodies differ from the component body_names")
        self.robot_body_row = np.full(m.nbody, -1, dtype=int)
        for r, n in enumerate(self.body_names):
            self.robot_body_row[mj_bodies.index(n)] = r
        self.obstacle_col = {}
        for g in range(m.ngeom):
            name = m.geom(g).name or ""
            if name.startswith(sc["obstacle_geom_prefix"]):
                self.obstacle_col[g] = int(name[len(sc["obstacle_geom_prefix"]) :])
        self.n_obs = len(self.boxes)
        if sorted(self.obstacle_col.values()) != list(range(self.n_obs)):
            raise ValueError("obstacle geoms do not map one-to-one onto the boxes")
        self._obstacle_geom = np.zeros(m.ngeom, dtype=bool)
        self._obstacle_geom[list(self.obstacle_col)] = True
        self.pelvis_ipos = m.body_ipos[m.jnt_bodyid[0]].copy()
        self.t = 0.0
        self.lift_m = 0.0
        self._warn0 = 0

    def reset(self, start=None):
        """Write a start state and settle it like Physics.reset. `start` is one of:
        - a scene start {'xy': [x, y], 'yaw': r} (optional 'qpos' (36) and 'qvel' (35) replace the stand pose);
        - a Physics start {'pos', 'quat', 'lin', 'ang', 'q', 'dq'} (written as given, no float32 cast);
        - a tuple (root13, q, dq) as MjPlant.start takes it.
        Scene starts pass through float32 as do. Returns lift_m (>= 0), the raise out of the floor."""
        if start is None:
            start = {"xy": [0.0, 0.0], "yaw": 0.0}
        if isinstance(start, (tuple, list)):
            root13, q, dq = start
            phys = self._physics_start(root13, q, dq)
        elif "pos" in start:
            phys = {
                k: np.asarray(start[k], dtype=np.float64).copy()
                for k in ("pos", "quat", "lin", "ang", "q", "dq")
            }
        else:
            phys = self._physics_start(*self.scene_start(start))
        self._write(phys)
        self.lift_m = float(self.data.qpos[2] - phys["pos"][2])
        self._warn0 = self._bad_warnings()
        return self.lift_m

    def scene_start(self, start):
        """(root13, q, dq) float32 for a scene-file start {'xy', 'yaw', 'qpos'?, 'qvel'?}."""
        if start.get("qpos") is not None:
            qp = np.asarray(start["qpos"], dtype=np.float64)
            qv = np.zeros(35) if start.get("qvel") is None else np.asarray(start["qvel"], dtype=np.float64)
            ang_w = quat_matrix(qp[3:7]) @ qv[3:6]
            root13 = np.concatenate([qp[:7], qv[:3], ang_w]).astype(np.float32)
            return root13, qp[7:].astype(np.float32), qv[6:].astype(np.float32)
        return stand_start(start.get("xy", (0.0, 0.0)), float(start.get("yaw", 0.0)), self.comp)

    @staticmethod
    def _physics_start(root13, q, dq):
        root13 = np.asarray(root13, dtype=np.float64)
        return dict(
            pos=root13[:3].copy(),
            quat=root13[3:7].copy(),
            lin=root13[7:10].copy(),
            ang=root13[10:13].copy(),
            q=np.asarray(q, dtype=np.float64).copy(),
            dq=np.asarray(dq, dtype=np.float64).copy(),
        )

    def _write(self, s):
        mujoco, m, d = self.mujoco, self.model, self.data
        mujoco.mj_resetData(m, d)  # sim.scene.set_state
        d.qpos[0:3] = s["pos"]
        d.qpos[3:7] = np.asarray(s["quat"]) / np.linalg.norm(s["quat"])
        d.qpos[7:] = s["q"]
        d.qvel[0:3] = s["lin"]
        d.qvel[3:6] = quat_matrix(d.qpos[3:7]).T @ np.asarray(s["ang"])
        d.qvel[6:] = s["dq"]
        mujoco.mj_forward(m, d)
        self.t = 0.0
        lowest = self.lowest_foot_z()  # Physics.reset: drop onto the floor if a foot sphere penetrates it
        if lowest < 0.0:
            d.qpos[2] -= lowest
            mujoco.mj_forward(m, d)

    def lowest_foot_z(self):
        m, d = self.model, self.data
        zs = [d.geom_xpos[g][2] - m.geom_size[g][0] for g in self.foot_spheres]
        return float(min(zs)) if zs else 0.0

    # ------------------------------------------------------------------ tick
    def measure(self):
        """MjPlant.measure (float32) plus root_com_linear_velocity_w."""
        d = self.data
        q = d.qpos.copy()
        r = quat_matrix(q[3:7])
        out = {
            "qpos": q.astype(np.float64).astype(np.float32),
            "dq": d.qvel[6:].copy().astype(np.float32),
            "root_linear_velocity_w": d.qvel[0:3].copy().astype(np.float32),
            "root_angular_velocity_w": (r @ d.qvel[3:6]).astype(np.float32),
        }
        # _make_plant.measure: Isaac scores the root COM velocity (com_velocity_offset on the float32 values)
        offset = np.cross(out["root_angular_velocity_w"], quat_matrix(out["qpos"][3:7]) @ self.pelvis_ipos)
        out["root_com_linear_velocity_w"] = (out["root_linear_velocity_w"] + offset).astype(np.float32)
        return out

    def pd(self, target, q, dq):
        tau = self.kp * (np.asarray(target, dtype=np.float64) - q) - self.kd_explicit * np.asarray(dq)
        return np.clip(tau, -self.effort, self.effort)

    def step(self, q_target):
        """One control tick: the PD law before each of `decimation` physics steps. Returns the capture
        {positions (4, 3), quaternions (4, 4), contact_forces (4, B, O, 3)} float32, reset bool, target float64."""
        mujoco, m, d = self.mujoco, self.model, self.data
        target = np.asarray(q_target, dtype=np.float64).reshape(29)
        pos, quat, force, single = [], [], [], 0.0
        nb = len(self.body_names)
        for _ in range(self.decimation):
            d.ctrl[:] = self.pd(target, d.qpos[7:], d.qvel[6:])
            mujoco.mj_step(m, d)
            self.t += self.sim_dt
            pos.append(d.qpos[0:3].copy())
            quat.append(d.qpos[3:7].copy())
            force.append(contact_force_matrix(m, d, self.robot_body_row, self.obstacle_col, nb, self.n_obs))
            single = max(single, self.max_point_force())
        warn = self._bad_warnings()
        reset = warn > self._warn0
        self._warn0 = warn
        return {
            "positions": np.asarray(pos, dtype=np.float32),
            "quaternions": np.asarray(quat, dtype=np.float32),
            "contact_forces": np.asarray(force, dtype=np.float32).reshape(len(pos), nb, self.n_obs, 3),
            "reset": bool(reset),
            "target": target,
            "point_force_n": single,
        }

    def max_point_force(self):
        """The largest normal force (N) at any single robot-box contact point now: a second contact measure, the one
        other arenas report. (contact_force_matrix) sums the points of each body-box pair, so it reads higher."""
        d = self.data
        if d.ncon == 0 or self.n_obs == 0:
            return 0.0
        g = d.contact.geom[: d.ncon]
        o1, o2 = self._obstacle_geom[g[:, 0]], self._obstacle_geom[g[:, 1]]
        other = np.where(o1, g[:, 1], g[:, 0])
        best, f6 = 0.0, np.zeros(6)
        for i in np.flatnonzero((o1 != o2) & self.robot_geom[other]):
            self.mujoco.mj_contactForce(self.model, d, int(i), f6)
            best = max(best, abs(float(f6[0])))
        return best

    def _bad_warnings(self):
        w, W = self.data.warning, self.mujoco.mjtWarning
        return (
            int(w[W.mjWARN_BADQACC].number)
            + int(w[W.mjWARN_BADQPOS].number)
            + int(w[W.mjWARN_BADQVEL].number)
        )

    # ------------------------------------------------------------------ helpers
    def finite(self):
        d = self.data
        return bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
