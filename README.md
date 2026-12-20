# Ludobots Project 11 — Marching to the Beat

The continuation includes [advanced projects, the graduate DiffLudobots track, and replication commands](research/README.md).

This final-project experiment adds a central pattern generator to the quadruped from Project 10. When enabled, a sine wave takes the torso touch channel's place in the controller. The other eight contact channels remain connected. The trace keeps both the real torso contact and the value supplied to the neural net.

At seed 14, run the contact-only, slow-rhythm, and fast-rhythm conditions with 110 evaluations each. Every controller gets 1,000 physics steps, a 0.2-radian motor range, and a 12 N·m torque limit per joint. Lower signed x indicates more leftward displacement.

```sh
for cycles in 0 2 8; do
    python3 search.py --seed 14 --cpg-cycles "$cycles" --output-dir "data/cpg/seed-14/cycles-$cycles"
done
```

The paired experiment uses seeds 11 through 16. At each seed the three variants start with the same weight matrices and receive the same sequence of mutation draws. Each variant evolves its own controllers. The runs save their best controller, its ancestor, and all evaluated scores and mutation decisions to the output directory.

Replay a winner with its original rhythm setting. The analysis plots the input wave, foot contact, and signed x trajectory from the resulting trace.

```sh
python3 generate.py --body quadruped --seed 14
python3 simulate.py --body quadruped --headless --cpg-cycles 8 \
    --brain data/cpg/seed-14/cycles-8/best.nndf --data-dir data/replay-14-fast
python3 analyze.py --body quadruped --data-dir data/replay-14-fast --output data/replay-14-fast/trace.png
```

`--cpg-cycles` gives the number of input oscillations over 1,000 physics steps. Zero uses the original torso contact. Omit `--headless` to watch the PyBullet replay.

- [Ludobots O. The Final Project, Marching to the Beat](https://www.reddit.com/r/ludobots/wiki/finalproject/)
- [Ludobots Q. A/B Testing](https://www.reddit.com/r/ludobots/wiki/abtesting/)
