# Evolutionary robotics experiments

Read [the lab guide](README.md) for commands and [the research handoff](LUMIERE.md) before designing a new study. Treat versioned results under `evidence/` as archived runs. Write scratch runs to `data/research/` with distinct filenames.

Run `python -m research.replicate` when validating a change to an evaluator, controller or report. Keep previously saved controller weights and the original course branches replayable. When a change alters recorded behavior, document the reason and rerun the appropriate paired comparison.

Define the unit of comparison, hypothesis, seeds, primary metric and simulation budget before training. Record candidate counts, rollout counts and integration steps. Preserve held-out cases for evaluation after selection. Report failed replays and surprising behaviors with the logs that show them.
