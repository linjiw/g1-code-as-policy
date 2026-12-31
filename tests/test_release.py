"""Installed-wheel tests. No external evaluator or fixture paths."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from g1nav import robot
from g1nav.hl_nav.forecast import kernel
from g1nav.scenes import SCENES, generate
from g1nav.simulation import Simulation


class Release(unittest.TestCase):
    def test_generated_inputs(self):
        for name in SCENES:
            a, b = generate(name, 42), generate(name, 43)
            self.assertEqual(a, generate(name, 42))
            self.assertNotEqual(a["start"], b["start"])
            self.assertNotEqual(a["goals"], b["goals"])

    def test_invalid_download_not_installed(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.xml"
            with self.assertRaises(ValueError):
                robot._install(path, b"invalid", robot.ADAPTED)
            self.assertFalse(path.exists())

    def test_reject_bad_target(self):
        with self.assertRaises(ValueError):
            Simulation(dict(goals=[[np.nan, 1]]))

    def test_native_code(self):
        from g1nav.motion.skills import preview

        self.assertTrue(callable(kernel()))
        self.assertTrue(callable(preview.kernel()))

    def test_short_deadline_is_enforced(self):
        scene = generate("slalom", 42)
        scene["deadline_s"] = 0.02
        outcome = Simulation(scene, seed=42).run()
        self.assertEqual(outcome.status, "timeout")
        self.assertFalse(outcome.clean_point)
        self.assertEqual(outcome.seconds, 0.02)

    def test_real_rollouts(self):
        robot.robot_dir()
        with patch("g1nav.robot.urlopen", side_effect=AssertionError("Unexpected network access")):
            for scene in SCENES:
                with self.subTest(scene=scene):
                    sim = Simulation(generate(scene, 42), seed=42)
                    q0 = []

                    def observe(sim, tick, goal):
                        if tick == 1:
                            q0.append(sim.plant.data.qpos.copy())

                    result = sim.run(observe)
                    self.assertTrue(result.clean_point, result)
                    self.assertEqual(result.goals_reached, 3 if scene == "tour" else 1)
                    self.assertEqual(result.scans, (round(result.seconds * 50) + 14) // 15)
                    self.assertEqual(len(q0[0]), 36)
                    self.assertGreater(np.linalg.norm(sim.plant.data.qpos[:2] - q0[0][:2]), 3)
                    if scene == "turn":
                        self.assertLessEqual(result.seconds, 4.48)
                    del sim
        self.assertFalse({"torch", "onnxruntime", "tensorflow"}.intersection(sys.modules))

    def test_sensor_modes(self):
        for mode in ("lidar", "depth"):
            with self.subTest(mode=mode):
                sim = Simulation(generate("turn", 43), seed=43, mode=mode)
                self.assertTrue(sim.run().clean_point)
                scan = sim.tracker.scan
                self.assertEqual(scan.depth_m is None, mode == "lidar")
                self.assertEqual(scan.lidar_m is None, mode == "depth")
                del sim
