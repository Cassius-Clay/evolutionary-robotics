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

## Worked research protocol

**Question.** Does training at two integration resolutions reduce the loss of forward travel when a frozen spring controller is replayed at a finer timestep?

**Design.** Compare fixed-step training at 4 ms with an alternating 4 ms and 2 ms curriculum. Use the same braced-box body and six prespecified initial controllers. Match the total integrated physics steps across arms and record the number of updates per arm. Hold out the 0.5 ms integrator. Every episode covers the same 2.48 seconds. Record absolute displacement, displacement lost when refining the timestep, peak height, and sustained contact. Include the untrained controller as a reference.

**Success criterion.** The mixed-resolution arm has a smaller median drop across paired seeds, while its median forward displacement at 0.5 ms stays at least as high. Report all paired values. The target is numerical transfer within this simulator.

**Observed.** Project 18 used 55,800 training integration steps in each arm and seeds 71–76. Held-out median travel increased from 0.83 m to 1.91 m with alternating training. The signed median drop increased from −0.037 m to −0.018 m. The combined success criterion was missed. Keep those two findings together in the research log.

**Follow-ups.** Projects 22 and 23 tested an agreement penalty and a smooth worst-resolution loss on fresh seeds. The first reduced the median displacement gap and also reduced held-out travel. The second reduced travel and widened the gap in its seed set. Re-run both nominated 0.25 ms checks before proposing a change. The command-tape study in Project 24 and the geometry ranking study in Project 25 give two more examples of comparing mechanisms under controlled interventions.

**Next replication.** Check the integration budget and replay the two seed-71 controllers at the finer step. Recreate the Project 26 optimizer comparison from seeds 131–140. Report its budget and score differences independently of the first six-seed comparison.

## Research task for the agent

Use the [quadruped reach protocol](body-transfer-protocol.md) and [results](media/Quadruped-Body-Transfer-Debrief.md) to plan an independent follow-up. Project 27 met the criterion against parallel hill climbing on both changed bodies. On the compact body the genetic algorithm led random sampling in three of six pairs. Project 28 met the within-body criterion on the compact quadruped and missed it on the extended quadruped. Reproduce a matched seed, check its eight shared starting controllers and all nine held-out transfer cells, then design a fresh-seed test that can distinguish better selection from a controller population that already contains useful gaits. Prespecify how the uniform random budget enters that comparison.

During onboarding, the Replication Checker identified that Project 26 reports the selection score on one training floor. [Project 29](optimizer-transfer-protocol.md) follows up on that observation. The held-out advantage persisted in eight of ten pairs and was about half as large on the four test conditions as on the training floor. Use the replay command to verify all 20 nominal and 80 held-out scores before interpreting the change. Keep a scratch re-run, a new-seed replication, and transfer to new physics conditions as separate entries in the experiment log.
