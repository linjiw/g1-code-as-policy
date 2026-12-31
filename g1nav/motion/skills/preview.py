"""One-step local shooting around a nominal jump in a separate flat-floor model."""

import ctypes
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

from g1nav.hl.gait import direction
from g1nav.plant import load_component


@lru_cache(1)
def kernel():
    root = Path(mj.__file__).resolve().parent
    library = root / f"libmujoco.so.{mj.__version__}"
    if not library.exists():
        library = root / f"libmujoco.{mj.__version__}.dylib"
    if not library.is_file():
        raise RuntimeError(f"MuJoCo {mj.__version__} native library not found under {root}")
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Jump prediction requires a C++17 compiler on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "preview.so"
        subprocess.run(
            [
                compiler,
                "-shared",
                "-fPIC",
                "-O3",
                "-std=c++17",
                "-I",
                root / "include",
                Path(__file__).with_name("rollout.cc"),
                library,
                "-o",
                so,
            ],
            check=True,
        )
        f = ctypes.CDLL(str(so)).simulate
    f.restype = ctypes.c_int
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, array, array, array, ctypes.c_int, ctypes.c_int]
    return f


def project(m, q, v, start, theta):
    d = mj.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = v
    frame = direction(theta + np.array([0, np.pi / 2]))
    d.qpos[:2] = frame @ (q[:2] - start)
    d.qvel[:2] = frame @ v[:2]
    mj.mju_mulQuat(d.qpos[3:7], np.array([np.cos(theta / 2), 0.0, 0.0, -np.sin(theta / 2)]), q[3:7])
    return d


@lru_cache(1)
def gains():
    config = load_component()["pd"]
    pd = np.array([*config["kp"], *config["effort_limit"]], dtype=np.float64)
    if pd.shape != (58,):
        raise ValueError("Expected 29 gains and 29 torque limits")
    return pd


def batch(m, d, cmds):
    if (
        (m.nq, m.nv, m.nu, m.nbody) != (36, 35, 29, 31)
        or m.ngeom < 46
        or m.ngeom - m.body_geomadr[1] != 45
        or d.model is not m
        or cmds.ndim != 3
        or not cmds.size
        or cmds.shape[-1] != 29
        or cmds.size > np.iinfo(np.int32).max // 2
    ):
        raise ValueError("expected a flat TG model and batch x tick x 29 targets")
    pd = gains()
    cmds = np.ascontiguousarray(cmds, dtype=np.float64)
    out = np.empty((len(cmds), cmds.shape[1], 36))
    if kernel()(m._address, d._address, pd, cmds, out, len(out), cmds.shape[1]):
        raise RuntimeError("Could not allocate MuJoCo prediction state")
    return out.transpose(2, 0, 1)


def score(r):
    invalid = ~np.isfinite(r).all(axis=(0, 2)) | (r[1] <= 0.1).any(1)
    if invalid.any():
        r = r.copy()
        r[:, invalid] = 0.0
        r[1, invalid] = 1.0

    def rm(a):
        return np.sqrt((a[:, -4:] ** 2).mean(1))

    def excess(a):
        return np.maximum(0, a.max(1))

    off = r[0] + (r[2] + r[4] / (34.0 * r[1])) * 0.242 - (r[10] + r[12] + 2 * r[31]) * 0.25
    side = r[28] + (r[27] - r[29] / (34.0 * r[1])) * 0.242 - r[30]
    cost = (
        rm(r[21]) * 0.14
        + rm(r[22]) * 0.14
        + rm(r[23]) * 0.09
        + rm(r[24]) * 0.12
        + excess(0.034 - r[26]) * 230
        + excess(r[33] - 0.725) * 120
        + excess(0.436 - r[7]) * 90
        + rm(off) * 37
        + rm(side) * 29
        + rm(r[2]) * 1.6
        + rm(r[27]) * 2.3
        + rm(r[3]) * 1.4
        + rm(r[9]) * 0.24
        + rm(r[34]) * 0.28
        + rm(r[5] - 0.49) * 3
        + rm(r[8] - 0.55) * 5
        + rm(r[11] - 0.01) * 40
        + rm(r[13] - 0.01) * 40
        + rm(r[32] - 0.01) * 32
        + rm(r[35]) * 8
        + rm(r[0] - 1.02) * 5
        + rm(r[28]) * 6
    )
    return np.where(invalid, np.inf, cost)


def tune(m, q, v, u, start, theta, j):
    d = project(m, q, v, start, theta)
    # Deterministic low-dimensional basis of paired impulses.
    t = np.arange(len(u))[j:]

    def bump(a, b):
        return np.clip(np.minimum(t - a + 1, b - t + 1) / 2, 0, 1)[:, None]

    basis = np.zeros((9, len(t), 29))
    if j == 0:
        basis[0][:, [0, 6]] = bump(0, 6) * 0.105
        basis[1][:, [4, 10]] = bump(0, 6) * 0.24
        basis[2][:, [3, 9]] = bump(0, 6) * 0.105
        basis[3][:, [3, 9]] = bump(0, 6) * [0.085, -0.085]
        basis[4][:, [0, 6]] = bump(0, 6) * [0.065, -0.065]
        basis[5][:, [1, 7]] = bump(0, 6) * 0.062
    else:
        basis[0][:, [0, 6]] = bump(j, 27) * 0.11
        basis[1][:, [3, 9]] = bump(j, 29) * 0.14
        basis[2][:, [4, 10]] = bump(j, 28) * 0.18
        basis[3][:, [0, 6]] = bump(j, 29) * [0.08, -0.08]
        basis[4][:, [3, 9]] = bump(j, 29) * [0.10, -0.10]
        basis[5][:, [1, 7]] = bump(j, 29) * 0.105
    basis[6][:, [0, 6]] = bump(max(15, j), 24) * 0.125
    basis[7][:, [1, 7]] = bump(max(15, j), 24) * 0.09
    basis[8][:, [0, 6]] = bump(26, 34) * 0.115
    rng = np.random.default_rng(512)
    spread = np.ones(9)
    center = np.zeros(9)
    best = center.copy()
    for it in range(5 if j == 0 else 3):
        x = rng.normal(size=(28, 9)) * spread + center
        x[:2] = [center, best]
        controls = u[None, j:] + np.einsum("bn,ntj->btj", x, basis, optimize=True)
        r = batch(m, d, controls)
        cost = score(r) + 0.03 * (x * x).sum(1)
        order = cost.argsort()
        elite = x[order[:6]]
        best = x[order[0]].copy()
        center = 0.55 * best + 0.45 * elite.mean(0)
        spread = 0.32 * spread + 0.41 * elite.std(0)
        if cost[order[0]] < 1.28:
            break
    return controls[order[0]]
