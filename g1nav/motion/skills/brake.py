"""Shape a flat-ground brake for the implicit-damping model."""

import numpy as np

from g1nav.hl_rooms.brake import BRAKE


def brake(x):
    u = BRAKE.copy()
    for k, j in enumerate([0, 3, 4, 1, 6, 9, 10, 7, 14]):
        u[:, j] += np.interp(np.arange(len(u)), [0, 6, 13, 19, 24, 31, 33], [0, *x[k::9], 0])
    return u
