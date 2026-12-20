# Project 29. Optimizer transfer on held-out floors

Lumiere’s replay confirmed the Project 26 scores and identified that its 104-evaluation comparison measured the training floor. Freeze both winning controllers from each of its ten seeds, 131–140, before running any new tests. Replay their original floor and four new conditions with friction and starting yaw varied. Training used friction 0.50 at 0°. The test combinations are 0.15 at 0°, 0.36 at +9°, 0.72 at −9°, and 1.15 at 0°.

Use positive leftward travel in metres and average the four test cases per controller. The genetic algorithm meets the criterion if it has a higher paired mean and wins at least seven of ten seed pairs on held-out floors. Report the mean effect in each condition and its size compared with the previously measured effect on the training floor. The seed is the paired experimental unit. A controller is never selected or adjusted using these tests.

## Debrief

The genetic algorithm met the criterion, with eight of ten wins and a mean test advantage of 0.195 m. Its advantage on the training floor was 0.402 m. Mean travel fell for both methods across the four test cases.

| Floor friction | Starting yaw | Mean hill-climber travel | Mean genetic travel | Difference |
| ---: | ---: | ---: | ---: | ---: |
| 0.15 | 0° | 0.045 m | 0.228 m | +0.183 m |
| 0.36 | +9° | 0.153 m | 0.456 m | +0.303 m |
| 0.72 | −9° | 0.236 m | 0.436 m | +0.200 m |
| 1.15 | 0° | 0.129 m | 0.224 m | +0.095 m |
| Average | | 0.141 m | 0.336 m | +0.195 m |

| Seed | Held-out advantage of genetic search |
| ---: | ---: |
| 131 | +0.623 m |
| 132 | −0.093 m |
| 133 | +0.109 m |
| 134 | +0.086 m |
| 135 | −0.054 m |
| 136 | +0.002 m |
| 137 | +0.301 m |
| 138 | +0.309 m |
| 139 | +0.237 m |
| 140 | +0.434 m |

The trials vary friction and yaw in pairs. The results describe how the controllers transfer under these combinations. Repeat the test with a crossed design to estimate the separate effects of friction and yaw.

`python -m research.optimizer_transfer` produces the table inputs. `python -m research.replicate` verifies the frozen replays against the [raw archive](evidence/optimizer_transfer.json.gz).
