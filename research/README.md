# Evolutionary robotics lab

Run these commands from the repository root. The notebook-free experiments use Python 3.12, NumPy, PyBullet, and Numba. Matplotlib is needed for the figures. The Python scripts keep seeds, controller weights, fitness histories, evaluation budgets, and held-out scores together. The lab reports simulated results.

## Course foundations

| Projects | Skills and source |
| --- | --- |
| 1–3 | [Simulation](https://github.com/Cassius-Clay/evolutionary-robotics/tree/simulation), [rigid bodies](https://github.com/Cassius-Clay/evolutionary-robotics/tree/manylinks), and [joints](https://github.com/Cassius-Clay/evolutionary-robotics/tree/joints) |
| 4–7 | [Touch](https://github.com/Cassius-Clay/evolutionary-robotics/tree/sensors), [motors](https://github.com/Cassius-Clay/evolutionary-robotics/tree/motors), [neurons](https://github.com/Cassius-Clay/evolutionary-robotics/tree/neurons), and [synapses](https://github.com/Cassius-Clay/evolutionary-robotics/tree/synapses) |
| 8–9 | [Random search](https://github.com/Cassius-Clay/evolutionary-robotics/tree/randomsearch), [single hill climbing](https://github.com/Cassius-Clay/evolutionary-robotics/tree/hillclimber), and [parallel hill climbing](https://github.com/Cassius-Clay/evolutionary-robotics/tree/parallelhc) |
| 10–11 | [The quadruped](https://github.com/Cassius-Clay/evolutionary-robotics/tree/quadruped) and [the rhythm controller](https://github.com/Cassius-Clay/evolutionary-robotics/tree/finalProject) |

## Project sequence

| Project | Question or build | Command |
| --- | --- | --- |
| 12. Genetic algorithm and A/B testing | Does adding tournament selection and crossover beat independent hill climbing on the quadruped at the same evaluation budget? | `python -m research.bullet_studies genetic --seeds 21 22 23 24 25 26` |
| 13. Phototaxis | Can a two-eye differential-drive robot approach a light at a held-out bearing? Compare an evolved policy, hand-wired control, and blinded replay. | `python -m research.phototaxis --train-field front` |
| 14. Friction transfer | Does varying the floor during training improve travel on held-out friction and yaw pairs? | `python -m research.bullet_studies terrain --seeds 31 32 33 34 35 36 --generations 10` |
| 15. Light approach from behind | Does adding rear bearings at training time improve the same six held-out light approaches? Reuse the seeds and total evaluation budget of Project 13. | `python -m research.phototaxis --train-field circle --output data/research/phototaxis_circle.json` |
| 16. Timestep sensitivity | Do frozen mass–spring controllers retain displacement when the integration step is divided by two, four, and eight? | `python -m research.timestep_audit` |
| 17. Leg failure | Does training with a front or back leg disabled improve travel with an unseen left or right leg failure? | `python -m research.bullet_studies damage --seeds 61 62 63 64 65 66 --generations 10` |
| 18. Mixed timestep training | Does alternating 4 and 2 ms training updates stabilize frozen controllers at a 0.5 ms test step? | `python -m research.multiresolution` |
| 19. Crossover ablation | Does crossover add anything once tournament selection, mutation, and survivor selection are matched? | `python -m research.bullet_studies crossover --seeds 81 82 83 84 85 86` |
| 20. Delayed touch | How does delaying the measured contact stream change forward travel for the same frozen controllers? | `python -m research.latency` |
| 21. Training with delayed touch | Does training at 0, 4, and 12 steps of sensory delay improve travel at the held-out delays of 2, 8, 20, and 30 steps? | `python -m research.bullet_studies latency_training --seeds 91 92 93 94 95 96 --generations 10` |
| 22. Agreement between timesteps | Does penalizing disagreement between the 4 ms and 2 ms simulator losses improve transfer to a 0.25 ms integrator? | `python -m research.resolution_penalty` |
| 23. Worst-resolution training | Does emphasizing the worse training loss preserve forward travel at the finest, held-out simulator setting? | `python -m research.resolution_penalty --study worst` |
| 24. Feedback versus command replay | Is the same motor-command tape enough when the floor changes or a leg fails? | `python -m research.feedback` |
| 25. Body ranking after learning | Do three spring-frame aspect ratios keep the same ranking after their controllers learn at equal budgets? | `python -m research.morphology` |
| 26. New-seed optimizer replication | Does the genetic algorithm retain its advantage over parallel hill climbing on ten fresh seeds? Keep the original budget and task. | `python -m research.bullet_studies genetic --seeds 131 132 133 134 135 136 137 138 139 140 --output data/research/genetic_replication.json` |
| 27. Optimizer performance across bodies | Does the genetic algorithm beat parallel hill climbing after changing the reach of the upper legs? Include pure random search at the same budget. | `python -m research.body_transfer` |
| 28. Frozen controller transfer | Do controllers retain travel across body geometries and held-out floors, and does retraining on the target geometry help? | `python -m research.body_transfer` |
| 29. Optimizer transfer on held-out floors | Do the Project 26 winners keep their advantage outside the training floor and orientation? | `python -m research.optimizer_transfer` |

The quadruped retains the eight-cycle controller input and 0.2-radian joint target range from Project 11. Projects 12 and 19 use 104 controller evaluations per method and seed. Projects 14, 17, and 21 evaluate 88 controllers and three cases per controller, giving 264 training rollouts per method and seed. The held-out trials happen after selection. Project 21 compares mean signed x over the four held-out delays and logs the zero-delay replay independently. Phototaxis uses an idealized planar differential drive with directional light readings, and each candidate sees five training lights. A trial stops on entering a radius of 0.30 m.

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

Run `python -m research.replicate` against the published `.json.gz` files in `research/evidence/`. This checks matched physics budgets, nominated quadruped replays, the nine seed-151 cross-body transfer cells, all 100 Project 29 rollouts, held-out phototaxis and sensor ablations, numerical gradients, and every archived frozen-controller timestep comparison. Seeds are experimental units. Score differences describe these bodies, budgets, and test conditions. The [quadruped reach protocol](body-transfer-protocol.md) and [optimizer transfer study](optimizer-transfer-protocol.md) record the prespecified criteria.

For the research agent’s onboarding exercise and a first protocol, see [Lumière research handoff](LUMIERE.md).

## Debrief and demonstrations

- [Evolutionary-Robotics-Research-Debrief.docx](media/Evolutionary-Robotics-Research-Debrief.docx)
- [advanced-quadruped-research-demo.mp4](media/advanced-quadruped-research-demo.mp4)
- [phototaxis-research-demo.mp4](media/phototaxis-research-demo.mp4)
- [diffludobots-graduate-demo.mp4](media/diffludobots-graduate-demo.mp4)
- [Quadruped-Body-Transfer-Debrief.md](media/Quadruped-Body-Transfer-Debrief.md)
- [quadruped-body-transfer-demo.mp4](media/quadruped-body-transfer-demo.mp4)

## Course and research references

- [Josh Bongard, Evolutionary Robotics, Spring 2025](https://www.youtube.com/playlist?list=PLAuiGdPEdw0ggk4S5RWhwMSuR5Wr0g-Df)
- [Ludobots final-project options](https://www.reddit.com/r/ludobots/wiki/finalproject/) and [A/B testing](https://www.reddit.com/r/ludobots/wiki/abtesting/)
- [DiffLudobots C3, Optimizing motorized springs](https://www.youtube.com/watch?v=a8xdX9FOG-Q) and [E2, Achieving optimization](https://www.youtube.com/watch?v=xth8y0CccxQ)
- [Hu et al., DiffTaichi](https://arxiv.org/abs/1910.00935)
- [Peng et al., Dynamics randomization](https://arxiv.org/abs/1710.06537)
