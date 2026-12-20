# Evolutionary robotics lab

Run these commands from the repository root. The notebook-free experiments use Python 3.12, NumPy, PyBullet, and Numba. Matplotlib is needed for the figures. The Python scripts keep seeds, controller weights, fitness histories, evaluation budgets, and held-out scores together. The lab reports simulated results.

## Project sequence

| Project | Question or build | Command |
| --- | --- | --- |
| 12. Genetic algorithm and A/B testing | Does adding tournament selection and crossover beat independent hill climbing on the quadruped at the same evaluation budget? | `python -m research.bullet_studies genetic --seeds 21 22 23 24 25 26` |
| 13. Phototaxis | Can a two-eye differential-drive robot approach a light at a held-out bearing? Compare an evolved policy, hand-wired control, and blinded replay. | `python -m research.phototaxis --train-field front` |
| 14. Friction transfer | Does varying the floor during training improve travel on held-out friction and yaw pairs? | `python -m research.bullet_studies terrain --seeds 31 32 33 34 35 36 --generations 10` |
| 15. Light approach from behind | Does adding rear bearings at training time improve the same six held-out light approaches? Reuse the seeds and total evaluation budget of Project 13. | `python -m research.phototaxis --train-field circle --output data/research/phototaxis_circle.json` |
| 16. Timestep sensitivity | Do frozen mass–spring controllers retain displacement when the integration step is divided by two, four, and eight? | `python -m research.timestep_audit` |
| 17. Leg failure | Does training with a front or back leg disabled improve travel with an unseen left or right leg failure? | `python -m research.bullet_studies damage --seeds 61 62 63 64 65 66 --generations 10` |

The quadruped retains the eight-cycle controller input and 0.2-radian joint target range from Project 11. Project 12 uses 104 controller evaluations per method and seed. Projects 14 and 17 evaluate 88 controllers and three cases per controller, giving 264 training rollouts per method and seed. The held-out trials happen after selection. Phototaxis uses an idealized planar differential drive with directional light readings, and each candidate sees five training lights. A trial stops on entering a radius of 0.30 m.

## Graduate track

`python -m research.diff_projects` runs the local DiffLudobots sequence. The simulator uses unit point masses, Hooke springs, smooth ground contact and friction, and semi-implicit integration. The course’s spring designs and tutorials informed the milestones. The forward simulator and backward pass are implemented in NumPy and Numba.

| Module | Demonstration |
| --- | --- |
| A. Setup | Check a falling mass against the closed-form discrete trajectory. |
| B. Passive springs | Simulate one spring, the four-spring box, and the six-spring braced box. |
| C. Motorized springs | Modulate rest lengths and compare eight hand-designed phase settings. |
| D. Neural control | Generate random weights and biases for sine, cosine, and two smooth ground-proximity inputs. |
| E. Optimization | Check six adjoint directions against central differences. Take one improving gradient step, train box and worm controllers over six seeds, then replay at held-out friction and timesteps. |

The optimized objective rewards positive x displacement with a small penalty for mean squared activation. Each spring has a bias and four inputs. In the main training runs, Adam uses 100 backward passes per seed and the best weights are retained. The finite-difference and finer-timestep tests address separate questions. Gradient agreement checks differentiation of the discrete model, while finer-step playback checks whether conclusions depend on the integrator resolution.

## Evidence and replication

Run `python -m research.replicate` against the published `.json.gz` files in `research/evidence/`. This checks matched physics budgets, three nominated quadruped replays, held-out phototaxis and sensor ablations, numerical gradients, and every archived timestep comparison. Seeds are experimental units. Score differences describe these bodies, budgets, and test conditions.

For the research agent’s onboarding exercise and a first protocol, see [Lumière research handoff](LUMIERE.md).

## Course and research references

- [Josh Bongard, Evolutionary Robotics, Spring 2025](https://www.youtube.com/playlist?list=PLAuiGdPEdw0ggk4S5RWhwMSuR5Wr0g-Df)
- [Ludobots final-project options](https://www.reddit.com/r/ludobots/wiki/finalproject/) and [A/B testing](https://www.reddit.com/r/ludobots/wiki/abtesting/)
- [DiffLudobots C3, Optimizing motorized springs](https://www.youtube.com/watch?v=a8xdX9FOG-Q) and [E2, Achieving optimization](https://www.youtube.com/watch?v=xth8y0CccxQ)
- [Hu et al., DiffTaichi](https://arxiv.org/abs/1910.00935)
- [Peng et al., Dynamics randomization](https://arxiv.org/abs/1710.06537)
