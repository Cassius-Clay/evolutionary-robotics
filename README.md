# Ludobots Project 4 — Touch Sensors

Run these commands from this checkout with Python 3, `pybullet`, `numpy`, and `matplotlib` installed.

```sh
python3 generate.py
python3 simulate.py
python3 analyze.py
```

The two touch sensors read the `BackLeg` and `FrontLeg` links after each step. Each prints `+1` for contact and `−1` without contact. Let the body drop or grab a leg to change its reading. The NumPy traces are written to `data/` for the plot.

Add `--headless` to run without a simulation window. To save the plot, use `python3 analyze.py --output contacts.png`. Both scripts accept `--data-dir` to keep different runs in their own folders.

The earlier `--body hook` coordinate exercise still runs passively. It has numbered links and does not write leg traces.

The bundled `pyrosim/` source is from [Josh Bongard's course repository at commit `7594e89`](https://github.com/jbongard/pyrosim/tree/7594e8978d14672b0d09b3905a42eaa88b877ec5). Its SDF writer adds the world element expected by the installed version of PyBullet.

[Ludobots F. Sensors](https://www.reddit.com/r/ludobots/wiki/sensors/)
