# G1 Code as Policy

**[Project website ↗](https://linjiwang.com/g1-code-as-policy/)** · [12 full runs](https://linjiwang.com/g1-code-as-policy/#watch) · [Simulation results](REPRODUCING.md)

[![G1 crosses rubble, runs around a barrier and ducks under a low beam in three simulations.](https://raw.githubusercontent.com/linjiw/g1-code-as-policy/d43b63c6d093a6ddf944402414fffe6d61637873/media/g1-navigation.gif)](https://linjiwang.com/g1-code-as-policy/)

A simulated Unitree G1 navigates with a map and live sensor readings. Handwritten code controls all 29 joints without a neural network.

## Run it

On Linux, use Git, a C++17 compiler and either [uv](https://docs.astral.sh/uv/) or Python 3.11–3.12 with `pip` and `venv`.

```bash
git clone --depth 1 https://github.com/linjiw/g1-code-as-policy.git
cd g1-code-as-policy
./demo.sh --view
```

The first run installs dependencies and downloads the robot model. Watch G1 weave around obstacles toward the green circle.

For a three-stop route, run `./demo.sh --scene tour --view`. Without a display, run `./demo.sh`.

[More examples](examples/README.md) · [Navigation code](g1nav/navigation/policy.py) · [Robot model](ROBOT.md) · [Code license (Apache 2.0)](LICENSE)
