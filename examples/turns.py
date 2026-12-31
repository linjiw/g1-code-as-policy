"""Reproduce the independent standing-start check or draw a new batch."""

import argparse
import gc
import json
import os
from collections import Counter

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from g1nav.scenes import generate
from g1nav.simulation import Simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=int, default=3229733560628834372)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if args.master < 0 or args.count < 1:
        parser.error("Choose a nonnegative master seed and positive count")
    rng = np.random.default_rng(args.master)
    jobs = [
        (int(rng.integers(100_000, 2**60)), float(rng.uniform(0.55, 1.55)), ("both", "depth", "lidar")[i % 3])
        for i in range(args.count)
    ]
    totals = Counter()
    passed = Counter()
    for seed, speed, mode in jobs:
        sim = Simulation(generate("turn", seed), seed=seed, speed=speed, mode=mode)
        result = sim.run()
        totals[mode] += 1
        passed[mode] += int(result.clean_point)
        print(json.dumps(dict(seed=seed, speed=speed, mode=mode, **result.as_dict())), flush=True)
        del sim
        gc.collect()
    print(json.dumps({"trials": totals, "clean_point": passed}))
    return int(passed != totals)


if __name__ == "__main__":
    raise SystemExit(main())
