"""Reproducible proprioceptive noise in MuJoCo joint order."""

import numpy as np

PROPRIO_NOISE = (("gravity", 0.05, 3), ("ang_vel", 0.2, 3), ("joint_pos", 0.01, 29), ("joint_vel", 0.5, 29))
ISAAC_TO_MJ = np.array(
    [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
)
MJ_TO_ISAAC = np.argsort(ISAAC_TO_MJ)


class ProprioNoise:
    def __init__(self, seed, key, scale=1.0):
        self.seed, self.key, self.scale = int(seed), int(key), float(scale)
        self.rng = np.random.default_rng([self.seed, self.key, 80])

    def draw(self):
        s = self.scale
        d = {k: self.rng.uniform(-a * s, a * s, n) for k, a, n in PROPRIO_NOISE}
        return np.concatenate(
            (d["joint_pos"][MJ_TO_ISAAC], d["joint_vel"][MJ_TO_ISAAC], d["ang_vel"], d["gravity"])
        )
