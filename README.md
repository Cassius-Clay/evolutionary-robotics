# Ludobots — Parallel Hill Climber

```sh
python3 search.py --seed 9 --population 5 --generations 19 --workers 4
```

Each lineage starts with six random weights. In each generation, each parent produces one child by rerolling one weight uniformly in [−1, 1]. The child replaces its own parent only when its signed x displacement is lower. This command uses 100 physics evaluations, consisting of five initial parents and five children per generation for 19 generations.

The main process draws weights and applies selection in lineage order. Workers each open their own PyBullet client and write each controller into its own temporary directory. Use `--workers 1` to run the same experiment in sequence. The `hillclimber` branch runs one lineage and the `randomsearch` branch samples independent controllers.

The complete history and replayable brains are saved in `data/parallelhc/`. Generate the model files with `python3 generate.py`, then use `python3 simulate.py --brain data/parallelhc/best.nndf` to replay the winner. Substitute `initial.nndf` to replay the winner’s starting controller.

[Ludobots M. The Parallel Hill Climber](https://www.reddit.com/r/ludobots/wiki/parallelhc/)
