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
