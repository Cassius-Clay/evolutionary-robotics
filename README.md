# Ludobots Project 3 — Joints

Run both commands from this checkout with Python 3 and `pybullet` installed.

```sh
python3 generate.py
python3 simulate.py
```

`generate.py` creates `world.sdf` and `body.urdf`. The first file places a background cube in the scene. The second defines three one-metre cube links. `Torso` is the root, with a revolute hinge connecting it to each of `BackLeg` and `FrontLeg`. PyBullet's default motor force is released so the joints move when you grab a leg in the viewport. Run `python3 simulate.py --headless` to run the same 1,000 steps without a window.

For the coordinate exercise, generate and run the seven-link hook.

```sh
python3 generate.py --body hook
python3 simulate.py --body hook
```

The generated SDF and URDF files are local build outputs. Earlier versions are available on the `simulation`, `onelink`, and `manylinks` branches.

The bundled `pyrosim/` source is from [Josh Bongard's course repository at commit `7594e89`](https://github.com/jbongard/pyrosim/tree/7594e8978d14672b0d09b3905a42eaa88b877ec5). Its SDF writer adds the world element expected by the installed version of PyBullet.

[Ludobots E. Joints](https://www.reddit.com/r/ludobots/wiki/joints/)
