# G1 simulation model

The demo obtains the 29-joint G1 from [Unitree Robotics' public robot description](https://github.com/unitreerobotics/unitree_ros/tree/dd4fa6866e523ad61324f658d63736e4eda3a6e4/robots/g1_description). The source is pinned to commit `dd4fa6866e523ad61324f658d63736e4eda3a6e4`. The robot description and meshes are downloaded separately. Running the demo does not require ROS or the Unitree SDK.

The upstream repository includes a [BSD 3-Clause license](https://github.com/unitreerobotics/unitree_ros/blob/dd4fa6866e523ad61324f658d63736e4eda3a6e4/LICENSE). The [complete notice](THIRD_PARTY/Unitree.txt) accompanies this project. A second copy is cached with the model. The policy and benchmarks are independent of Unitree Robotics.

## First run

The demo fetches the files automatically. To prepare them separately, run this command in the project environment.

```sh
python -m g1nav.robot
```

The command prints the model directory. The initial download uses about 18 MiB from `raw.githubusercontent.com`. The cache root defaults to `~/.cache`. Set `XDG_CACHE_HOME` to use another directory. The downloader uses only the Python standard library.

## Offline runs

On a connected system, run the command above. Copy its entire output directory, including `LICENSE`, `upstream.xml`, `g1_29dof.xml` and `g1_meshes/`, to the same relative location under the target computer's cache root.

```text
g1-code-as-policy/dd4fa6866e523ad61324f658d63736e4eda3a6e4/
```

The first call in each process validates the adapted XML, all 36 STL meshes and license against pinned SHA-256 digests. A valid cache works with the network disabled. A damaged adapted XML can be rebuilt from a verified copy of the upstream XML. Missing or damaged downloads are fetched again. A failed verification or unavailable required download stops the run.

## Contact geometry

The adapter points the mesh directory at `g1_meshes` and adds a collision geometry at each rubber hand's visual pose. This lets the benchmark count hand contact with obstacles. Both hand meshes are unchanged. The adapter checks that the resulting XML has SHA-256 digest `f0830187557bb5b6f011e1941dac8b53c601f8645df84087778f231c3e15fc6a`.

The prepared MJCF and all 36 meshes matched the evaluation assets byte for byte. With MuJoCo 3.13.0, both the standard and high-grip configurations gave identical compiled model arrays and identical joint positions and velocities over 100 physics steps, on a flat floor and with a box obstacle. This is a model equivalence check. Navigation performance requires separate closed-loop trials.
