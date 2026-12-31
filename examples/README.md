# Try another route

Run these commands from the repository root after [setup](../README.md#run-it). Omit `--view` to run without a display.

```bash
./demo.sh --scene tour --view
./demo.sh --scene rubble --seed 123 --view
./demo.sh --scene beam --sensor depth --view
./demo.sh --scene turn --sensor lidar --view
```

Choose `slalom`, `beam`, `threshold`, `turn`, `tour` or `rubble`. Change `--seed` to vary the route. The robot uses a map in every scene. By default it also uses both the depth camera and laser scanner.

## Make your own map

Edit [doorway.json](doorway.json) to move the walls or add destinations. The robot visits the goals in order.

```bash
./demo.sh --map examples/doorway.json --view
```

Positions and heights use metres. Use `center_xy` for the centre of each wall and `half_xy` for half its width and depth. The angle `yaw` is in radians.

## Record a video

On Linux with EGL and FFmpeg, choose a new output filename.

```bash
MUJOCO_GL=egl ./demo.sh --scene slalom --record slalom.mp4
```

## Run from Python

Use the Python interpreter in `.venv` to run a simulation and print how many goals G1 reached.

```python
from g1nav.scenes import generate
from g1nav.simulation import Simulation

scene = generate("tour", seed=42)
run = Simulation(scene, seed=42, speed=0.9, mode="both")
result = run.run()
print(result.status, result.goals_reached)
```

See [simulation results](../REPRODUCING.md) to repeat the tests across all six scenes.
