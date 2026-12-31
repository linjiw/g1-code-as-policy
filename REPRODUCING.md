# Reproducing a G1 rollout

There are two different experiments. The public demo builds its own scenes from code and requires no benchmark installation. The V12 film and comparison table use original benchmark scenes, judges and their original scoring splits. Those evaluation assets are not redistributed here.

## Public experiments

Use a clean checkout on Linux x86-64 with Python 3.11 and a C++17 compiler. The demo pins MuJoCo 3.13.0, NumPy 2.4.6 and SciPy 1.15.3. The [model adapter](ROBOT.md) verifies the downloaded MJCF and 36 meshes. The installed package can run from outside the checkout.

```bash
./demo.sh --benchmark --seed 42 --trials 3 --json > smoke.jsonl
./demo.sh --benchmark --seed 1788451625 --trials 10 --json > check.jsonl
.venv/bin/python -I examples/turns.py > turns.jsonl
```

For each scene the benchmark increments the supplied seed once per trial. Each seed draws a new start, yaw, goal and scene parameters from a reproducible generator. The same seed across scenes pairs some coordinates. These are six scene families, not sixty unrelated buildings. The 10-seed range was chosen after the controller was fixed. Change the starting seed to generate another batch.

| Public scene | Seed 42 time in simulation | Seeds 42–44 | Seeds 1788451625–1788451634 |
| --- | ---: | ---: | ---: |
| Slalom | 12.38 s | 3/3 | 10/10 |
| Low beam | 12.70 s | 3/3 | 10/10 |
| Threshold | 12.66 s | 3/3 | 10/10 |
| Tight turn from rest | 3.90 s | 3/3 | 10/10 |
| Three stops without reset | 46.38 s | 3/3 | 10/10 |
| Rubble | 15.84 s | 3/3 | 10/10 |

All counts in this table require both arrival and clean point contact. Every run begins from rest. A global plan arrives after 10 control ticks. The feedback loop runs every 20 ms, with four 5 ms physics substeps, range observations every 15 ticks and seeded proprioceptive noise. The robot and its predictor have separate state. The goal radius is 0.4 m. A single-goal task requires horizontal speed at most 2 m/s for five consecutive ticks inside that radius. The tour requires speed at most 0.1 m/s for 50 ticks at each stop. The tight turn allows 4.48 seconds. Other examples allow 30 seconds per leg.

A simulation reset, pelvis height below 0.38 m or tilt above 0.8 radians fails the task. Contact above 5 N on a body–obstacle pair ends a public run. The clean point measure also requires a peak force of at most 15 N at any single robot–obstacle contact. Speeds in the output are measured from the trajectory. The peak is the largest horizontal displacement over a one-second window.

The short turn exposed two failures on development seeds 42–44 when starting from rest. The release adds a longer initial load transfer and evaluates alternatives with a model-based preview. The independent [turn experiment](examples/turns.py) draws 100 seeds and cruise speeds from 0.55 to 1.55 m/s with master seed 3229733560628834372. Both sensors, depth only and LiDAR only are used in rotation. All 100 reached the goal with clean point contact, in 3.82–4.24 seconds. The controller can prioritize the deadline over the requested cruise speed. To run a fresh trial set, pass a new `--master`. A zero failure count on these samples does not guarantee the same success rate on new maps.

## Original benchmark comparison

[The V12 table](https://linjiw.github.io/g1-code-as-policy/results.csv) covers 2,549 main trials in 28 suites. The robot reached its destination in 2,543 trials (99.76%) and passed 2,542 trials (99.73%) under the original suite rules. The original test split accounted for 1,453 successes in 1,458 trials. Each CSV `all` row already includes its `dev` and `test` rows.

Twenty-four suites reached at least 99% success. The `rooms`, `novel` and `tour` suites each passed 188/188. These four fell below 99%.

| Suite | Passed | Success rate |
| --- | ---: | ---: |
| `arena/ltrain-dz1` | 59/60 | 98.33% |
| `gemini/comprehensive` | 109/111 | 98.20% |
| `gemini/hta` | 73/74 | 98.65% |
| `wbp/ltrain-dzf1` | 58/60 | 96.67% |

Use each suite's own contact metric when reading the CSV. Arena and the room tasks report point force, Gemini reports total force, and WBP has no separate clean flag. On `matched/55`, the robot arrived in 275/275 trials and passed the 15 N point-force limit in 274/275.

For an integration check, we installed the standalone wheel into an isolated environment and supplied its policy factories to the original local evaluation harness. We retained the original physics, judges, time budgets, start states, seeds, goals and split assignments. The policy was denied imports from the evaluation workspace and access to its files. Inference and recorded motion lookup were disabled. The external harness still needs the original assets to score these suites.

We reran all 2,764 frozen trials. All 71 files in the installed policy package matched the files from a fresh install of [the public release](https://github.com/linjiw/g1-code-as-policy/commit/5cc12497d1f1b367d463c63b0d363558fb2cf3a4) by SHA-256.

| Panel | V12 successes | Release successes | Trials with any changed field |
| --- | ---: | ---: | ---: |
| Main, 28 suites | 2,542/2,549 | 2,542/2,549 | 0 |
| Separate speed stress tests | 215/215 | 215/215 | 0 |

All 78,159 compared fields matched the archive, including the same seven failed trials. We excluded wall time, CPU time and planning time. The speed panel includes 15 moving-start tight turns with a 4.48 s deadline. This comparison checks whether packaging the controller changed its behavior on fixed inputs. For new randomized inputs, use the public experiments above.

The line counts in the film refer to the historical V12 control sources. This release also packages a simulator, model downloader, example generator, CLI and viewer. It removes legacy runners and uses normal package imports. The new standing-start branch is separate from the original moving-start turn test.
