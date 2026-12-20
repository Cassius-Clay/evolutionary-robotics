# Ludobots Project 5 — Motors and Open-Loop Control

Run these commands from this checkout with Python 3, `pybullet`, `numpy`, and `matplotlib` installed.

```sh
python3 generate.py
python3 simulate.py
python3 analyze.py
```

The default run drives both revolute joints through five cycles at an amplitude of π/4 radians. The front leg leads by π/4 radians. PyBullet limits each motor to 12 N·m by default. Contact readings are recorded alongside the target and measured joint angles. The commands depend on elapsed steps, so this is open-loop control.

Add `--headless` to run without a simulation window. Save plots with `python3 analyze.py --output motor-traces.png`. Both scripts accept `--data-dir` so that different runs can be compared.

Use `--motion` to select an exercise. `--max-torque` sets the limit in N·m, and `--seed` controls the random targets.

| Mode | Command |
| --- | --- |
| `hold` | Hold the back joint at zero and leave the front joint passive. |
| `tiptoe` | Set the two joints to opposite 45° angles. |
| `random` | Draw seeded targets between −π/2 and π/2 for both joints. |
| `sway` | Send a single sine cycle in sync. |
| `opposed` | Send a single cycle with a 180° phase difference. |
| `in-phase` | Send five cycles in sync. |
| `gait` | Send five cycles with a 45° front-leg phase lead. |

The bundled `pyrosim/` source is from [Josh Bongard's course repository at commit `7594e89`](https://github.com/jbongard/pyrosim/tree/7594e8978d14672b0d09b3905a42eaa88b877ec5). Its SDF writer adds the world element expected by the installed version of PyBullet.

[Ludobots G. Motors](https://www.reddit.com/r/ludobots/wiki/motors/)
