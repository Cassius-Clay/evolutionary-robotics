# Ludobots C. One Link

Run both commands from this checkout with Python 3 and `pybullet` installed.

```sh
python3 generate.py
python3 simulate.py
```

`generate.py` uses Pyrosim to write `box.sdf`. PyBullet loads the one-metre cube and steps the world for 1,000 iterations. Gravity is zero in this exercise, so the cube stays where it starts until you grab or push it. On macOS, drag the cube to move it.

Run `python3 simulate.py --headless` for a run without the window or display pauses.

The bundled `pyrosim/` source is from [Josh Bongard's course repository at commit `7594e89`](https://github.com/jbongard/pyrosim/tree/7594e8978d14672b0d09b3905a42eaa88b877ec5). Its SDF writer adds the world element expected by the installed version of PyBullet.

[Ludobots C. One Link](https://www.reddit.com/r/ludobots/wiki/onelink/)
