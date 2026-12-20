# Archived results

These runs used Python 3.12.7, NumPy 1.26.4, Numba 0.60.0, and PyBullet 3.2.7 on an arm64 Mac. [The commands](../README.md) reproduce the runs and `python -m research.replicate` checks the archived evidence against the simulator.

| Study | Observed result |
| --- | --- |
| Genetic algorithm | At 104 evaluations per method and seed, mean leftward travel was 0.724 m for the genetic algorithm and 0.456 m for parallel hill climbing. The genetic algorithm won five of six pairs. |
| Phototaxis | The evolved policies arrived at 17 of 36 held-out lights. The hand-wired policy arrived at 3 of 6. Disabling the light readings for the evolved policies left 3 arrivals in 36. |
| Friction transfer | Mean leftward travel on held-out friction and yaw pairs was 0.278 m with varied-floor training and 0.178 m with fixed-floor training. Varied-floor training led in four of six seed pairs. |
| Full-circle light training | Widening the training bearings to include two behind the start produced 20 of 36 held-out arrivals, compared with 17 under front-only training. Two seed pairs improved and four tied. |
| Differentiable robots | Mean positive x travel improved from −0.095 m to +2.941 m for the braced box and from +0.060 m to +1.135 m for the worm. The braced box one-step loss went from 0.719 to 0.228. The maximum directional check error was below 0.000002. |
| Timestep sensitivity | The frozen seed-53 box travelled 3.021 m at 4 ms and 1.212 m at 0.5 ms over the same simulated duration. The seed-54 box retained about 4.0 m. |
| Leg failure | Held-out mean leftward travel was 0.157 m for healthy training and 0.156 m for fault training. The difference before rounding was under 0.5 mm. Two seed pairs favoured fault training, two favoured healthy training, and two tied. |
| Mixed timestep training | Median travel at the held-out 0.5 ms step was 1.906 m after alternating training and 0.834 m after fixed-step training. The signed median drop was −0.018 m after alternating and −0.037 m after fixed-step training. The combined criterion was missed. |
| Crossover ablation | Mutation-only population search averaged 0.719 m left. With crossover the mean was 0.720 m left. Each method led in three of six pairs. |
| Sensor latency | Mean leftward travel across 12 frozen quadruped controllers was 0.590 m at zero delay and 0.189 m at 125 ms delay. |
| Delayed-sensor training | Mean held-out leftward travel improved from 0.163 m with live-only training to 0.229 m with varied delays. Delayed training led in five of six pairs. |
| Timestep-agreement penalty | At equal integration cost, the penalty lowered the median held-out displacement gap from 0.300 m to 0.121 m. Median forward travel at 0.25 ms fell from 0.527 m to 0.156 m. The combined criterion was missed. |
| Worst-resolution training | At equal cost, emphasizing the worse simulated loss lowered median held-out travel from 0.877 m to 0.421 m and increased the median gap from 0.085 m to 0.308 m. |
| Feedback versus command replay | Nominal feedback and command tapes replayed identically. On the slippery floor, feedback averaged 0.183 m left, and the tapes averaged 0.305 m. On the grippy floor those means were 0.432 m and 0.531 m. |
| Spring body ranking | The lowest-loss shape changed after controller learning in five of six paired sets. The taller frame averaged 3.294 m forward at training friction and 2.455 m on two held-out friction settings. |
| New-seed optimizer replication | The genetic algorithm led in nine of ten new seed pairs. Its mean leftward travel was 0.740 m, compared with 0.338 m for independent hill climbing at 104 evaluations per seed and arm. |
| Optimizer performance across bodies | The genetic algorithm led hill climbing in 5/6 pairs on the compact body and 6/6 on the nominal and extended bodies. On the compact body, it led uniform random sampling in 3/6 pairs. |
| Frozen controller transfer | Target-body training improved mean held-out travel on the compact body from 0.302 to 0.511 m and led in 5/6 pairs. On the extended body the means were 0.258 and 0.262 m and target-body training led in 2/6, missing the two-body criterion. |
| Optimizer transfer on held-out floors | Across all 20 Project 26 winners, the genetic algorithm averaged 0.336 m left versus 0.141 m for hill climbing on new friction and yaw pairs. It led in 8/10 paired seeds. Its mean advantage fell from 0.402 m on the training floor to 0.195 m on the test cases. |

Most comparisons use six seeds. The optimizer replication uses ten additional seeds, and the frozen-controller timing and feedback studies use twelve winners from the first optimizer comparison. The archives hold the per-seed scores, selection histories, winner weights, and exact training and test conditions.
