# G1 Code as Policy

[Watch the film and full runs](https://linjiw.github.io/g1-code-as-policy/) · [Public model](ROBOT.md) · [Results](REPRODUCING.md) · [Apache 2.0](LICENSE)

A 29-joint G1 walks through a MuJoCo scene using ordinary Python, two C++ prediction kernels and feedback from simulated sensors. The policy plans footsteps, adjusts posture, selects footholds, predicts landings and controls joints at 50 Hz. It uses known static box geometry, odometry, joint measurements, depth and LiDAR.

No neural inference, gradient training, human demonstrations or motion capture are required. The controller includes small numerical tables of hand-authored and search-tuned motion parameters. It does not load a trained checkpoint. This is a simulation project. Hardware control and real-time deadlines have not been validated.

## Run it

The tested platform is Linux x86-64 with Python 3.11 and a C++17 compiler. Use [uv](https://docs.astral.sh/uv/) or a Python 3.11 / 3.12 installation with pip and venv. A GPU is optional for headless physics.

```bash
git clone --depth 1 --single-branch https://github.com/linjiw/g1-code-as-policy.git
cd g1-code-as-policy
./demo.sh
```

The launcher creates a local virtual environment, installs the package, downloads and verifies the robot from Unitree on first use, and runs the slalom. Look for `reached`, the measured route length and the maximum single-point contact force. Use `./demo.sh --view` on a Linux desktop for a live MuJoCo view. The green circle marks the current goal. The viewer closes when the run ends.

```bash
./demo.sh --scene tour --seed 42 --view
./demo.sh --scene rubble --sensor lidar
./demo.sh --scene threshold --sensor depth --speed 0.9
./demo.sh --benchmark --seed 42 --trials 3 --json > runs.jsonl
```

Each trial reports success or the reason it stopped. A failed trial gives the process a nonzero exit status after all requested trials finish. The scene names are `slalom`, `beam`, `threshold`, `turn`, `tour` and `rubble`. Requested cruise speed ranges from 0.45 to 1.60 m/s. Posture, distance, deadlines and terrain determine the actual speed. The default sensor mode combines depth and LiDAR. In every mode the planner receives the static map.

To record a video on a headless Linux host with EGL and FFmpeg, provide a new output path.

```bash
MUJOCO_GL=egl ./demo.sh --scene slalom --record slalom.mp4
```

After setup, use `.venv/bin/python -I -m g1nav` to run offline with the cached model. Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` when invoking Python directly for comparable timing. The launcher sets these automatically.

## Run a new route

A map uses metres and radians. Each box has a horizontal center, two positive half-extents, a bottom and a top height, and an optional yaw. The robot starts standing. Include any number of ordered goals. A mission uses one physics state throughout.

```bash
./demo.sh --map examples/doorway.json --seed 123
```

```python
from g1nav.scenes import generate
from g1nav.simulation import Simulation

scene = generate("tour", seed=42)
run = Simulation(scene, seed=42, speed=0.9, mode="both")
outcome = run.run()
print(outcome.status, outcome.goals_reached, outcome.peak_point_n)
```

## Validation

The six public scenes each passed 10/10 trials with arrival and clean point contact. A separate check of 100 randomized turns from rest passed 100/100 with a 4.48 s deadline. To repeat both checks after setup, run

```bash
./demo.sh --benchmark --seed 1788451625 --trials 10
.venv/bin/python -I examples/turns.py
```

The film covers a different set of 28 original suites. Their judges and scene assets are outside this repository. See [reproduction notes](REPRODUCING.md#original-benchmark-comparison) for the full comparison, including the four suites below 99%.

## Where to read the policy

| Path | Responsibility |
| --- | --- |
| [simulation.py](g1nav/simulation.py) | Schedule commands, deliver the plan after ten ticks and score a live rollout |
| [navigation/policy.py](g1nav/navigation/policy.py) | Pick maneuvers from the observed state, geometry and time budget |
| [navigation/run.py](g1nav/navigation/run.py) | Generate and evaluate turning and sprint trajectories |
| [navigation/stones.py](g1nav/navigation/stones.py) | Select stepping corridors and correct the starting stance |
| [navigation/rangefinder.py](g1nav/navigation/rangefinder.py) | Batch the camera and LiDAR ray queries |
| [hl/controller.py](g1nav/hl/controller.py) | Calculate joint targets from the planned support and feedback |
| [motion](g1nav/motion) | Predict candidate motions and recover from imperfect landings |
| [plant.py](g1nav/plant.py) | Apply joint PD control and measure contacts at four substeps per tick |

For a custom integration, `Stack` builds the planner and explicit-damping tracker. `TwinTracker` supports an externally supplied implicit-damping MuJoCo model and gain contract. The public examples run the explicit-damping plant. See [reproduction notes](REPRODUCING.md) for the distinction between public scenes and the original 28 benchmark suites.

## Tests

```bash
.venv/bin/python -I -m unittest discover -s tests -v
```

The source code is available under [Apache 2.0](LICENSE). The [model and mesh terms](ROBOT.md) apply separately. The film and simulation footage are hosted on the website branch and are outside the source license.
