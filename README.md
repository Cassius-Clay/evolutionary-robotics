# Ludobots Project 7 — Synapses

Run with Python 3, PyBullet, NumPy, and Matplotlib installed.

```sh
python3 generate.py
python3 simulate.py
python3 analyze.py
```

The generator writes the body to `body.urdf` and a weighted network to `brain.nndf`. Each physics step samples touch at the torso and both legs. For each motor neuron, the controller takes the weighted sum of its inputs and applies `tanh` to obtain the joint target in radians. The next physics step acts on that command and produces a fresh set of touch readings.

The default `left` wiring travelled −1.72 m along x in 1,000 steps on the flat floor at the default 12 N·m torque limit. The mirrored `right` wiring travelled +1.46 m in the same test. A fixed camera shows negative x as left and farther from the viewer.

| `--wiring` | Signals sent to the motors |
| --- | --- |
| `one` | Back-leg touch to the back motor at weight +1. |
| `two` | Both leg sensors to the back motor, each at weight +1. |
| `left` | Back-leg touch × −0.5 to the back motor. Back-leg touch × −0.5 plus front-leg touch × −1 to the front motor. |
| `right` | Back-leg touch × +1 plus front-leg touch × +0.5 to the back motor. Front-leg touch × +0.5 to the front motor. |

Rebuild the brain each time you change its wiring. Keep comparison runs in separate directories.

```sh
python3 generate.py --wiring right
python3 simulate.py --headless --data-dir data/right
python3 analyze.py --data-dir data/right
```

The weights live in `generate.py`. The [neurons branch](https://github.com/Cassius-Clay/evolutionary-robotics/tree/neurons) contains the earlier unwired brain. The bundled Pyrosim source is adapted from [Josh Bongard's course repository at commit 7594e89](https://github.com/jbongard/pyrosim/tree/7594e8978d14672b0d09b3905a42eaa88b877ec5).

[Ludobots J. Synapses](https://www.reddit.com/r/ludobots/wiki/synapses/)
