"""G1 whole-body balance controller. Solve inverse dynamics with a prescribed center of pressure."""

import math

import mujoco as mj
import numpy as np


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_err(goal, actual):
    r = goal @ actual.T
    return 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


def skew(p):
    x, y, z = p
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class Controller:
    def __init__(self, m, kp, kd):
        self.m = m
        self.d = mj.MjData(m)
        self.mass = m.body_mass.sum()
        self.kp, self.kd = kp, kd
        self.foot_ids = [m.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.upper = np.array(
            [0.0, 0.0, 0.0, 0.20, 0.20, 0.0, 0.65, 0.0, 0.0, 0.0, 0.20, -0.20, 0.0, 0.65, 0.0, 0.0, 0.0]
        )
        self.tucked = self.upper.copy()
        self.tucked[3:7] = [-0.12, 0.01, -0.21, -0.65]
        self.tucked[10:14] = [-0.12, -0.01, 0.21, -0.65]
        self.M = np.empty((35, 35))
        self.J = np.empty((2, 6, 35))
        self.Jdot = np.empty((6, 35))
        self.unknown = np.r_[0:2, 6:18]

    def control(self, q, v, gait, tick):
        d, m, M, J = self.d, self.m, self.M, self.J
        d.qpos[:] = q
        d.qvel[:] = v
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        mj.mj_subtreeVel(m, d)
        mj.mj_fullM(m, d, M)
        b = d.qfrc_bias
        k = min(tick, len(gait.loads) - 2)
        pos, vel, acc = (x[k] for x in gait.feet)
        angles, rates, deriv = (x[k] for x in gait.posture)
        z, pitch, yaw, waist = angles
        R = d.xmat[1].reshape(3, 3)

        # Balance in the horizontal plane using the current centroidal momentum.
        com = d.subtree_com[1]
        h = com[2] - gait.zmp[k, 2]
        H = d.subtree_angmom[1]
        cv = d.subtree_linvel[1, :2]
        xi = com[:2] + (cv + np.array([H[1], -H[0]]) / (self.mass * h)) / gait.omega[k]
        error = xi - gait.dcm[k]
        load = gait.loads[k].copy()
        centers = np.empty((2, 3))
        request = np.empty((2, 6))
        for j, body in enumerate(self.foot_ids):
            r = d.xmat[body].reshape(3, 3)
            point = d.xpos[body] + 0.035 * (r[:, 0] - r[:, 2])
            centers[j] = point
            mj.mj_jac(m, d, J[j, :3], J[j, 3:], point, body)
            mj.mj_jacDot(m, d, self.Jdot[:3], self.Jdot[3:], point, body)
            tw = J[j] @ v
            goal = rz(pos[j, 3])
            if gait.moving[k, j]:
                request[j, :3] = acc[j, :3] + 800 * (pos[j, :3] - point) + 45 * (vel[j, :3] - tw[:3])
                request[j, 3:] = 650 * rot_err(goal, r) - 38 * tw[3:]
                request[j, 5] += acc[j, 3] + 38 * vel[j, 3]
            else:
                request[j] = -22 * tw
            request[j] -= self.Jdot @ v
        # Shift pressure within the support polygon. Transfer load in double support.
        delta = gait.zmp[k, :2] + 3.1 * error - load @ centers[:, :2]
        line = centers[0, :2] - centers[1, :2]
        if 0 < load[0] < 1:
            change = np.clip(delta @ line / (line @ line + 0.001), -load[0], load[1])
            load[0] += change
            load[1] -= change
            delta -= line * change
        basis = rz(yaw)[:2, :2]
        offset = basis @ np.clip(basis.T @ delta, [-0.074, -0.024], [0.074, 0.024])
        cop = load @ centers
        cop[:2] += offset
        # Track pelvis, waist and arms. Legs and horizontal root accelerations
        # follow from foot accelerations and the two unactuated moment equations.
        a = np.zeros(35)
        a[2] = deriv[0] + 450 * (z - q[2]) + 34 * (rates[0] - v[2])
        a[3:6] = R.T @ (400 * rot_err(rz(yaw) @ ry(pitch), R))
        a[3:6] -= 32 * v[3:6]
        a[3:6] += R.T @ (
            rz(yaw)[:, 1] * (deriv[1] + 32 * rates[1]) + np.array([0.0, 0.0, deriv[2] + 32 * rates[2]])
        )
        upper = self.tucked if gait.compact else self.upper
        upper[2] = waist
        a[18:] = 400 * (upper - q[19:]) - 32 * v[18:]
        a[20] += deriv[3] + 32 * rates[3]
        if hasattr(gait, "counter"):
            a[18:] += gait.counter[k]
        moment = skew(q[:3] - cop)
        mat = np.vstack([J.reshape(12, 35), (R @ M[3:6] + moment @ M[:3])[:2]])
        rhs = np.r_[request.ravel(), -(R @ b[3:6] + moment @ b[:3])[:2]]
        # Unknowns are horizontal acceleration and 12 leg accelerations.
        # Each foot contributes six equations. The net ground wrench has
        # zero roll and pitch moments at the requested center of pressure.
        system = mat[:, self.unknown]
        target = rhs - mat @ a
        try:
            a[self.unknown] = np.linalg.solve(system, target)
        except np.linalg.LinAlgError:
            a[self.unknown] = np.linalg.lstsq(system, target, rcond=1e-5)[0]
        tau = M @ a + b
        force = tau[:3]
        torque = R @ tau[3:6] + skew(q[:3] - load @ centers) @ force
        tau = tau[6:] - (load[0] * J[0, :, 6:] + load[1] * J[1, :, 6:]).T @ np.r_[force, torque]
        # Target held for four Euler substeps. Compensate the mean velocity
        # and position seen by the plant's explicit PD motor.
        dt = 0.0075
        return q[7:] + dt * v[6:] + 0.0000625 * a[6:] + (tau + self.kd * (v[6:] + dt * a[6:])) / self.kp
