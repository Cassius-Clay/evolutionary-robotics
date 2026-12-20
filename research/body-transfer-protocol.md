# Quadruped reach and controller transfer

## Project 27. Optimizer performance across bodies

Change the reach of the four upper leg links from 1.00 m to 0.75 m or 1.25 m while keeping the lower legs, link masses, actuator settings, controller architecture, and rollout length fixed. The change moves the feet radially and alters the collision and inertial geometry of the upper legs.

Use seeds 151–156 with 104 candidate evaluations per seed, body, and method. Compare the genetic algorithm with parallel hill climbing on all three bodies. Include uniform random sampling with the same number of candidates and shared initial samples as a reference. Train on the nominal surface without yaw.

The primary metric is mean leftward travel by the selected controllers, paired by seed within each body. The genetic algorithm must improve the mean and win at least four of six pairs against parallel hill climbing on **both** novel reaches. Treat the nominal body and comparison with random sampling as references.

## Project 28. Frozen controller transfer

Freeze the genetic winner from every training body and replay each on every target body across the four previously defined held-out friction and yaw pairs. Match floor conditions, seed, and target body for each comparison. Use no held-out scores during selection.

The primary comparison tests whether training on the target body improves held-out travel compared with using the controller trained on the nominal body. For each seed, average across all four test cases. The result meets the criterion if the body-matched controllers improve mean travel and win at least four of six pairs on **both** novel reaches. Report the full nine-cell transfer matrix and all paired advantages.
