# Ludobots Project 10 — The Quadruped

Four upper legs extend from the torso. An upper hinge and a knee on each leg move in a vertical plane. The body has nine touch inputs, eight joint outputs, and a dense 9 × 8 matrix of synapse weights.

Run the course-sized search with 10 lineages and 10 generations. An initial evaluation per lineage gives 110 evaluations. The target range scales each neural output in radians. The seed, body, floor, 1,000 steps per trial, and 12 N·m motor limit stay fixed in this comparison.

```sh
python3 search.py --seed 10 --motor-range 0.2 --output-dir data/range-0.2
python3 search.py --seed 10 --motor-range 1 --output-dir data/range-1
```

The physics simulation reports the torso’s signed x displacement. Lower values indicate more leftward travel. Search uses separate PyBullet clients and writes `results.json`, `initial.nndf` and `best.nndf` in each run directory. Use `--workers 1` for serial evaluation.

```sh
python3 generate.py --body quadruped --seed 10
python3 simulate.py --body quadruped --brain data/range-1/best.nndf --motor-range 1
```

For numerical replay, add `--headless --data-dir data/replay`. `quadruped-traces.npz` contains the named sensors and joints, per-step contact values, commanded and measured joint angles, and the torso trajectory. Use the same `--motor-range` for evaluation and replay. `--body robot` retains the two-legged body and its original 1-radian range.

[Ludobots N. The Quadruped](https://www.reddit.com/r/ludobots/wiki/quadruped/)
