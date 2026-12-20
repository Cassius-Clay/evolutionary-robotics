# Lumière evolution and robotics research training

Use this guide with the evolutionary robotics project’s Experimenter, Analyst, and Replication Checker roles. The simulation lessons, source, and archived runs are in [Cassius-Clay/evolutionary-robotics](https://github.com/Cassius-Clay/evolutionary-robotics/tree/research-projects/research). Work from the commit you record in each run log.

## Onboarding exercises

1. Run `python -m research.replicate`. Record the commit, runtime and dependency versions, command, and observed outcome. Record any replay that differs and its size before interpreting it.
2. Explain the difference between a controller evaluation and a physics rollout. In Project 14, each controller faces three cases. Matching controller counts alone would miss a budget difference if the case counts changed.
3. Pull the seed-26 genetic search history and compare it with seed 24. Explain what crossover, selection, and single-weight mutation change, and report both outcomes before describing the paired mean.
4. Compare the phototaxis winners with their blinded replays. Use the front and circle training sets to distinguish transfer within the tested bearings from performance across other environments.
5. Re-run the derivative check and the seed-53 box at the original timestep and at one eighth of that timestep. Explain how a gradient can agree with finite differences while the simulated behavior still changes under a finer integrator.
6. Explain the leg-failure control. Front and back failures appear during training. The test disables left or right leg motors at two onset times. Name the score, test conditions, and budget before claiming transfer.

## Research workflow

- Write a falsifiable hypothesis, a primary metric, exact seeds, and a fixed evaluation budget before launching. Decide how you will interpret the paired results and what would count as failure.
- Keep training and test cases separate. Use the same body, controller architecture, initialization scheme, and budget between conditions unless one of them is the factor under study.
- Save the complete configurations, raw scores, winners, held-out results, and an evidence link. Re-run winners before summarizing. Use a separate replication record for an independent rerun.
- Check the actual motion. A displacement score can reward falling, ballistic motion, sliding, or numerical artifacts. Recover the mechanism with a matched ablation and a view of the rollout.
- Follow the project's existing protocol and review workflow. A code smoke test, a verified course reproduction, and independent confirmation answer different questions. Record which you completed.

## First research protocol

**Question.** Does training at two integration resolutions reduce the loss of forward travel when a frozen spring controller is replayed at a finer timestep?

**Design.** Compare fixed-step training at 4 ms with an alternating 4 ms and 2 ms curriculum. Use the same braced-box body and six prespecified initial controllers. Match the total integrated physics steps across arms and record the number of updates per arm. Hold out the 0.5 ms integrator. Every episode covers the same 2.48 seconds. Record absolute displacement, displacement lost when refining the timestep, peak height, and sustained contact. Include the untrained controller as a reference.

**Success criterion.** The mixed-resolution arm has a smaller median drop across paired seeds, while its median forward displacement at 0.5 ms stays at least as high. Report all paired values. The target is numerical transfer within this simulator.

**Before a larger run.** Reproduce the archived seed-53 loss of travel under timestep refinement and run a two-seed smoke test of the new training schedule. Have another role check the physics budget and hold-out condition before scaling.
