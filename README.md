# Ludobots Project 6 — Neurons

Run with Python 3, PyBullet, NumPy, and Matplotlib installed.

```sh
python3 generate.py
python3 simulate.py
python3 analyze.py
```

The generator writes the body to `body.urdf` and the brain to `brain.nndf`. The torso, back leg, and front leg feed touch values of −1 or +1 into sensor neurons 0, 1, and 2. Motor neurons 3 and 4 command the corresponding leg hinges. The five neurons have no synapses in this project, so both motor targets are normally zero.

Run `python3 simulate.py --probe` to send π/4 radians from both motor neurons and check how each hinge responds. The console shows the three sensor readings beside both targets. Use `--headless` for a batch run and `--data-dir data/probe` to keep its recordings separate. Plot that run with `python3 analyze.py --data-dir data/probe`.

The [refactoring checkpoint](https://github.com/Cassius-Clay/evolutionary-robotics/tree/refactoring) retains the tested open-loop gait from Project 5. The same motion is available here with `--motion gait`. The bundled Pyrosim source is adapted from [Josh Bongard's course repository at commit 7594e89](https://github.com/jbongard/pyrosim/tree/7594e8978d14672b0d09b3905a42eaa88b877ec5).

[Ludobots H. Refactoring](https://www.reddit.com/r/ludobots/wiki/refactoring/) and [Ludobots I. Neurons](https://www.reddit.com/r/ludobots/wiki/neurons/)
