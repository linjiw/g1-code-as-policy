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

[The V12 table](https://linjiw.github.io/g1-code-as-policy/results.csv) covers 2,549 main trials in 28 suites. The complete historical result was 2,542 successes. Twenty-four suites reached at least 99%. The four below target were Arena ltrain-dz1, Gemini comprehensive, Gemini HTA and WBP ltrain-dzf1. The three room groups each completed 188/188. The original test split completed 1,453/1,458. Each CSV main row includes its dev and test rows.

For an integration check, we installed the standalone wheel into an isolated environment and supplied its policy factories to the original local evaluation harness. We retained the original physics, judges, time budgets, start states, seeds, goals and split assignments. The policy was denied imports from the evaluation workspace and access to its files. Inference and recorded motion lookup were disabled. The external harness still needs the original assets to score these suites.

The initial check covered 63 main trials across all 28 suites, including all seven historical failures, plus 15 independent moving-start tight turns. All 2,172 compared fields matched the archive across the 78 trials. This includes the exact failures, with 56/63 and 15/15 successful runs respectively. Wall time, CPU time and planning time were excluded. This deliberately failure-enriched sample tests equivalence and is unsuitable for estimating success rates.

The line counts in the film refer to the historical V12 control sources. This release also packages a simulator, model downloader, example generator, CLI and viewer. It removes legacy runners and uses normal package imports. The new standing-start branch is separate from the original moving-start turn test.
