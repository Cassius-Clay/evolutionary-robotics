# Quadruped body transfer

Projects 27 and 28 tested optimizer performance and controller transfer on the same quadruped design at three upper-leg reaches. The trials ran in PyBullet on the Mac. Distance is leftward travel in metres, with a higher value indicating better performance. Seeds 151–156 were shared across conditions.

## Project 27. Optimizer performance across bodies

I generated compact, nominal, and extended bodies with upper-leg reaches of 0.75, 1.00, and 1.25 m. The lower legs, link masses, controller architecture, and actuator settings stayed fixed. The varied dimensions changed foot placement, collisions, and upper-leg inertia together. Each method started with the same eight controller samples in a given seed and evaluated 104 candidates on the same nominal floor.

| Body | Parallel hill climbing | Genetic algorithm | Uniform random search | Genetic wins vs. hill climbing | Genetic wins vs. random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 0.537 m | 0.793 m | 0.677 m | 5/6 | 3/6 |
| Nominal | 0.387 m | 0.709 m | 0.430 m | 6/6 | 6/6 |
| Extended | 0.269 m | 0.454 m | 0.277 m | 6/6 | 6/6 |

The genetic algorithm met the prespecified criterion of a higher mean and at least four paired wins over hill climbing on both changed bodies. On the compact quadruped, uniform random search beat hill climbing on average and won three pairs against the genetic algorithm. Which baseline is used changes the strength of the result.

## Project 28. Frozen controller transfer

I froze the genetic winner from each training body, then tested it on all three bodies at four held-out friction and yaw pairs. Each cell below averages the four test cases for all six seeds. The target cells use independently selected weights from the same training conditions, with the training body as the experimental factor.

| Training body | Compact test body | Nominal test body | Extended test body |
| --- | ---: | ---: | ---: |
| Compact | 0.511 m | 0.362 m | 0.181 m |
| Nominal | 0.302 m | 0.401 m | 0.258 m |
| Extended | 0.047 m | 0.197 m | 0.262 m |

| Seed | Compact advantage over nominal training | Extended advantage over nominal training |
| --- | ---: | ---: |
| 151 | +0.206 m | −0.061 m |
| 152 | +0.115 m | −0.034 m |
| 153 | +0.217 m | +0.072 m |
| 154 | −0.307 m | +0.198 m |
| 155 | +1.003 m | −0.001 m |
| 156 | +0.019 m | −0.148 m |

Training on the compact target body improved held-out travel by 0.209 m on average and led in five of six pairs. Training on the extended target body improved the mean by 0.004 m and led in two pairs. The two-body criterion required a positive mean and at least four wins on each target, so it was missed.

The video replays seed 151 under the held-out floor friction of 0.15. It illustrates one of the six pairs. The archive includes every seed, training history, controller, and held-out score.

[Experiment protocol](https://github.com/Cassius-Clay/evolutionary-robotics/blob/research-projects/research/body-transfer-protocol.md) · [Research commands](https://github.com/Cassius-Clay/evolutionary-robotics/tree/research-projects/research) · [Raw results](https://github.com/Cassius-Clay/evolutionary-robotics/blob/research-projects/research/evidence/body_transfer.json.gz)
