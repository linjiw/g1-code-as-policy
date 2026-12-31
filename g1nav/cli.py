"""Run the G1 controller on a procedural scene or your own static map."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

from .scenes import SCENES, generate
from .simulation import Simulation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scene", choices=SCENES, default="slalom")
    source.add_argument("--map", type=Path, help="Read a scene JSON file")
    source.add_argument("--benchmark", action="store_true", help="Run all procedural scenes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=1, help="Number of consecutive seeds per scene")
    parser.add_argument("--speed", type=float, default=0.9, help="Requested cruise speed in m/s")
    parser.add_argument("--sensor", choices=("both", "depth", "lidar"), default="both")
    parser.add_argument("--json", action="store_true", help="Print one JSON record per trial")
    video = parser.add_mutually_exclusive_group()
    video.add_argument("--view", action="store_true", help="Follow the robot in the MuJoCo viewer")
    video.add_argument("--record", type=Path, metavar="FILE.mp4", help="Record an MP4 with FFmpeg")
    args = parser.parse_args(argv)
    if args.trials < 1 or args.seed < 0 or not 0.45 <= args.speed <= 1.6:
        parser.error("Use nonnegative seeds, positive trial counts and a speed in [0.45, 1.6]")
    if (args.benchmark or args.trials != 1) and (args.view or args.record):
        parser.error("Run a single trial when viewing or recording")
    if args.record and (args.record.suffix.lower() != ".mp4" or args.record.exists()):
        parser.error("Choose a new .mp4 path")
    if args.view and sys.platform == "linux" and not os.environ.get("DISPLAY"):
        parser.error("No display. Use --record with MUJOCO_GL=egl or run headless.")
    custom = json.loads(args.map.read_text()) if args.map else None
    failed = 0
    for name in SCENES if args.benchmark else ("custom" if args.map else args.scene,):
        passed = clean = 0
        for seed in range(args.seed, args.seed + args.trials):
            scene = custom if args.map else generate(name, seed)
            sim = Simulation(scene, seed=seed, speed=args.speed, mode=args.sensor)
            if args.view or args.record:
                from .visual import play

                result = play(sim, args.record)
            else:
                result = sim.run()
            del sim
            gc.collect()
            passed += result.reached
            clean += result.clean_point
            failed += int(not result.clean_point)
            if args.json:
                print(
                    json.dumps(
                        dict(
                            scene=name,
                            seed=seed,
                            speed=args.speed,
                            sensor=args.sensor,
                            start=scene["start"],
                            goals=scene["goals"],
                            **result.as_dict(),
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
            else:
                print(
                    f"{name} | seed {seed} | {result.status} | {result.goals_reached}/{result.goals_total} goals"
                    f" | {result.distance_m:.2f} m in {result.seconds:.2f} s | {result.scans} scans"
                    f" | peak 1 s {result.peak_1s_mps:.3f} m/s | point force {result.peak_point_n:.2f} N"
                    f" | {' → '.join(result.motions)}",
                    flush=True,
                )
        if not args.json and (args.benchmark or args.trials > 1):
            print(
                f"  {name}    reached {passed}/{args.trials}    clean_point {clean}/{args.trials}", flush=True
            )
    return int(bool(failed))
