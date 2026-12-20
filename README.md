# Ludobots — Single Hill Climber

```sh
python3 search.py --seed 9 --generations 99
```

The first candidate has six random weights. For each generation, the program copies the current parent, rerolls one weight uniformly in [−1, 1], and evaluates the child. The child replaces its parent only if its signed x displacement is lower. An initial evaluation plus 99 children gives 100 evaluations.

The complete history and replayable brains are saved in `data/hillclimber/`. Generate the model files with `python3 generate.py`, then use `python3 simulate.py --brain data/hillclimber/best.nndf` to replay the winner. Substitute `initial.nndf` to see where the same lineage started. The related `randomsearch` branch samples independent controllers.

[Ludobots L. The Hill Climber](https://www.reddit.com/r/ludobots/wiki/hillclimber/)
