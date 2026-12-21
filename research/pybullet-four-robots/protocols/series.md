# Experiment 004 | Four robots in PyBullet

Use PyBullet 3.2.7 in DIRECT mode. Run each task on its own GitHub-hosted Linux runner and each seed in its own job within a process pool. Record build metadata, timings and hashes. Larger physics engines do not automatically improve physical accuracy. The experiment compares simulated results. Physical validation would require held-out real measurements.

## First test: fixed designs

Evaluate the exact champion, paired uniform winner and actual founder from each of the five earlier runs on the three corresponding PyBullet courses. Use completion as the primary measure of transfer, since dynamics, feasible motions and some shaping terms change. Keep previously drawn parameters unchanged. A failed transfer can reflect port assumptions.

## Second test: repeat evolution

Use the unchanged optimizer and starting distributions with the new dynamics. Seeds are 101, 211, 307, 419, 523. For each run, initialize 48 uniform genomes. Retain the best four and create 44 mutated children at each generation for 60 generations. The best of three distinct sampled population members becomes the single parent. Mutation probability per locus is max(0.18, 2/d) with at least one selected locus. Reflect Gaussian perturbations at 0 and 1, with scale declining linearly from 0.17 to 0.035. Redraw each selected locus with probability 0.08. Prefer older identifiers for tied scores. Compare against 2,640 additional independent uniform genomes with seed offset 50,000 plus the same 48 founders. Compare scores and count successful finishes separately. Each task defines its own objective.

Test both final training winners under two fixed environmental changes without further optimization. Count successes by course and mechanism. For each film, use the middle-ranked evolved run by training score with ties resolved by seed. Select up to six evenly spaced actual family members by parent-link position. Birth generation and selection generation are distinct. Replay trajectories and check every champion, all held-out results, sampled training results and the full ancestry and random draw sequence. No claims of physical validation or general superiority follow from a score comparison.
