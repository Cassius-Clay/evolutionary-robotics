# Ludobots Project 8 — Random Search

The robot has three touch inputs and two motor outputs. Every input connects to both outputs, giving six independently adjustable weights. Sample the weights and evaluate five controllers on the same body and floor.

```sh
python3 search.py --trials 5 --seed 8
```

Each trial resets the physics, runs for 1,000 steps at the 12 N·m motor limit, and scores signed x displacement. Lower is better because negative x is leftward in the demonstration view. The trial scores and weights are stored in `data/random-search/results.json`. The best controller is saved as `best.nndf` in the same directory.

To replay it with the simulator window open, first generate the body's model files.

```sh
python3 generate.py --seed 8
python3 simulate.py --brain data/random-search/best.nndf
```

`generate.py --wiring ones` gives all six connections weight +1. The `positive` preset samples [0, 1], and `random` samples [−1, 1]. Reusing an existing brain file repeats the same controller. Use `--output-dir` to retain separate search runs.

The seed-8 five-trial run selected trial 2 at −0.5601 m. The default dependency setup is Python 3 with PyBullet, NumPy, and Matplotlib. Pyrosim is adapted from [Josh Bongard's course repository at commit 7594e89](https://github.com/jbongard/pyrosim/tree/7594e8978d14672b0d09b3905a42eaa88b877ec5).

[Ludobots K. Random Search](https://www.reddit.com/r/ludobots/wiki/randomsearch/)
