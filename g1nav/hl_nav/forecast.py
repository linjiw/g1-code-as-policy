"""Recheck takeoff, mid-air and landing motion choices with the G1's own model."""

import ctypes
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np


@lru_cache(1)
def kernel():
    path = Path(mj.__file__).resolve().parent
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Landing prediction requires a C++17 compiler on PATH")
    with TemporaryDirectory() as work:
        lib = Path(work) / "predict.so"
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O3",
                "-I",
                path / "include",
                Path(__file__).with_suffix(".cc"),
                path / ("libmujoco.so." + mj.__version__),
                "-o",
                lib,
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).cost
    fn.restype = None
    fn.argtypes = [
        ctypes.c_void_p,
        *([np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 5),
        ctypes.c_int,
        ctypes.c_int,
    ]
    return fn


def landing(ctrl, q, v, pulse, tick):
    """Refine paired ankle, hip and knee commands. Preserve the incumbent as candidate zero."""
    t = np.arange(len(pulse))
    basis = np.zeros((8, len(pulse), 29))
    for k, (idx, amount, a, b) in enumerate(
        [
            ([0, 6], 0.057, 0, 5),
            ([3, 9], 0.045, 0, 4),
            ([4, 10], 0.13, 0, 5),
            ([0, 6], 0.11, 11, 20),
            ([3, 9], 0.10, 14, 22),
            ([0, 6], 0.13, 19, 26),
            ([4, 10], 0.2, 19, 27),
            ([3, 9], 0.115, 22, 29),
        ]
    ):
        basis[k][:, idx] = (np.clip(np.minimum(t - a + 1, b - t + 1) * 0.5, 0.0, 1.0) * amount)[:, None]
    basis = basis[:, tick:]
    basis = basis[np.any(basis != 0, axis=(1, 2))]
    # Antithetic perturbations use a fixed numerical integration design.
    # No benchmark randomness enters the motion search.
    rng = np.random.default_rng(803)
    best = np.zeros(len(basis))
    scale = 1.0
    pd = np.r_[ctrl.kp, ctrl.effort]
    for _ in range(2):
        perturb = rng.normal(size=(9, len(basis)))
        trials = best + scale * np.vstack([np.zeros_like(best), perturb, -perturb])
        commands = np.ascontiguousarray(pulse[None, tick:] + np.einsum("ij,jkl->ikl", trials, basis))
        costs = np.empty(len(trials))
        kernel()(ctrl.m._address, q, v, pd, commands, costs, len(costs), commands.shape[1])
        costs += 0.018 * np.sum(trials**2, axis=1)
        order = np.argsort(costs)
        best = trials[order[0]]
        scale *= 0.45
    result = pulse.copy()
    result[tick:] = commands[order[0]]
    return result
