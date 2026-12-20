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
| Leg failure | Held-out mean leftward travel was 0.157 m for both arms at three decimals. Two seed pairs favoured fault training, two favoured healthy training, and two tied. |

These observations use six seeds per comparison. The archives hold the per-seed scores, selection histories, winner weights, and the exact training and test conditions.
