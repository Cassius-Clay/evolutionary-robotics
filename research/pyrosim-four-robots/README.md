# Four robots in the Ludobots Pyrosim environment

This is a replay of [four original lineages](https://github.com/Cassius-Clay/evolutionary-robotics/actions/runs/50738673091). The designs are frozen so you can see the same robots as the earlier experiment. Five runs per task supply the same six family members as before. Each final design also faces two course changes. The workflow checks that recording leaves the scores unchanged in all 160 trials.

Pyrosim generates the bodies and joints in URDF, produces SDF worlds and maps joint names. The course library is the one at the repository root. PyBullet 3.2.7 integrates the dynamics. The thin adapter in code/course.py sets the original masses, primitive geometry and joint limits beyond the defaults in the course's box writer. These robots keep their evolved control equations. The course quadruped's neural network would control a different machine.

## Reproduce one task

Use CPython 3.11. From this directory in a fresh checkout, run

```sh
python -m pip install --only-binary=:all: -r requirements.txt
python code/replay.py acrobat
```

The other names are burrower, scavenger and amphibian. Read the summary and the models.zip directory of Pyrosim files in each job's results. To inspect the full search design, see [the original methods](../pybullet-four-robots/protocols/series.md). The archive includes separate motion and model files because some components are driven procedurally.

- The crawler's prismatic joints run along a guide. Changing sleeve diameter and wall pressure are calculated from joint positions.
- The hopper has a foot, a sliding head and a prescribed launch impulse. The platforms are static SDF geometry.
- The collector uses a planar chassis and separate jaw and payload colliders when grasping. A fixed constraint holds a captured disc.
- The paddle walker has a rigid hull and SDF terrain. Prescribed foot paths, buoyancy and drag produce forces on the hull.

These are idealized simulated machines. The recorded paths cannot establish hardware performance.

## Watch a family

The saved replay kit includes all poses. With a clean checkout, first run the task above or unpack its Actions artifact into `results/<task>/`. Install the display packages in the same environment.

```sh
python -m pip install Pillow==10.4.0 matplotlib==3.9.2 imageio-ffmpeg==0.6.0
python simulate.py acrobat --shot 6
python simulate.py scavenger --seed 419 --shot 8 --speed 0.5
```

The native PyBullet window plays scored Pyrosim poses. Space pauses, R restarts and C toggles camera tracking so you can orbit and zoom. Press Q to close. Use `--headless` to see measurements without opening a window. Add `--resimulate` to run the physics again where you invoke the command. That option checks the new trajectory's score and metrics against the archived values. Floating point results can vary across platforms.

| Robot | Featured seed | What to watch |
|---|---:|---|
| Burrower | 523 | The last sleeve on the left must clear the green stripe. Orange shows wall pressure. |
| Acrobat | 419 | The white line marks the middle of each landing. Compare the first jump with the final design. |
| Scavenger | 419 | The delivered discs turn green. In shot 8 the largest disc exceeds the opening. |
| Amphibian | 211 | Watch the stride change at the orange shoreline. The flag marks the finish. |

Shot 1 is the winner's founder. Shots 2–5 are ancestors, shot 6 is the winner, and shots 7–8 are the same winner on two changed courses. G denotes the generation in which the individual was born. Each film pairs shots 1 and 2, 3 and 4, 5 and 6, then 7 and 8. The faster trial holds its last pose. The two cameras track separately. The graph uses the shared trial clock.

## Rebuild the four films

The following commands use the archived poses, with no physics steps. You can append a robot name to either command to process one task. The cache contains the individual JPEG frames. The films use the course checkerboard, paired cameras, synthetic colors, time traces and a transparent cutaway of the water. Pyrosim describes the fixed-size pieces. Variable-length covers and sleeves follow the recorded dimensions in every frame. The physical model files alone omit the procedural forces and moving visual parts, so use the scripts to see complete motion.

```sh
python visuals/frames.py
python visuals/films.py
```

## Verification

[GitHub Actions run 50742763956](https://github.com/Cassius-Clay/evolutionary-robotics/actions/runs/50742763956) rebuilt these families. Each of the 160 recorded trials was also evaluated without recording. A separate comparison against the original PyBullet recordings found identical scores, outcomes, positions and orientations for all 160. This tests whether the port preserved the experiment. It does not measure physical accuracy.

The saved archive includes `reference/` with the relevant prior scenes and summaries. To compare the two recordings or point to another copy of the previous results, run

```sh
python verify_outputs.py --strict
python verify_outputs.py --reference /path/to/previous/results --json
```

