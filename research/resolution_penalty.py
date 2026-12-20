"""Compare average-loss training with an explicit timestep-agreement penalty."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.diff_projects import adam_step, neutral
from research.multiresolution import TRAIN_STEPS, replay
from research.springs import DT, make_body, rollout


TRAIN_RESOLUTIONS = (1, 2)
TEST_RESOLUTION = 16
PENALTIES = {"mean_loss": 0.0, "agreement_penalty": .35}
UPDATES = 30


def loss_and_gradient(coarse, fine, penalty, temperature):
    if temperature:
        losses = np.array([coarse[0], fine[0]])
        largest = losses.max()
        relative = np.exp((losses - largest) / temperature)
        blend = relative / relative.sum()
        objective = largest + temperature * np.log(relative.mean())
        return objective, blend[0] * coarse[-1] + blend[1] * fine[-1]
    delta = coarse[0] - fine[0]
    objective = .5 * (coarse[0] + fine[0]) + penalty * delta ** 2
    slope = .5 * (coarse[-1] + fine[-1]) + 2 * penalty * delta * (coarse[-1] - fine[-1])
    return objective, slope


def train(body, initial, penalty, temperature=0.0):
    weights = initial.copy()
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    history = []
    for step in range(1, UPDATES + 1):
        values = [rollout(body, weights, steps=TRAIN_STEPS * ratio, dt=DT / ratio, gradient=True)
                  for ratio in TRAIN_RESOLUTIONS]
        coarse, fine = values
        objective, slope = loss_and_gradient(coarse, fine, penalty, temperature)
        weights, first, second = adam_step(weights, slope, first, second, step)
        history.append({"update": step, "coarse_loss": coarse[0], "fine_loss": fine[0], "objective": objective})
    return weights, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--study", choices=("agreement", "worst"), default="agreement")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    agreement = args.study == "agreement"
    seeds = args.seeds or list(range(101, 107) if agreement else range(111, 117))
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Use distinct nonnegative seeds.")
    methods = {name: (penalty, 0.0) for name, penalty in PENALTIES.items()} if agreement else {
        "mean_loss": (0.0, 0.0), "smooth_worst_loss": (0.0, .25),
    }
    output = args.output or Path("data/research") / ("resolution_penalty.json" if agreement else "worst_resolution.json")
    body = make_body("braced_box")
    results = {}
    for seed in seeds:
        initial = np.random.default_rng(seed).normal(0, .24, neutral(body).shape)
        pair = {}
        for name, (penalty, temperature) in methods.items():
            weights, history = train(body, initial, penalty, temperature)
            coarse = replay(body, weights, 1)
            unseen = replay(body, weights, TEST_RESOLUTION)
            discrepancy = abs(coarse["x_m"] - unseen["x_m"])
            pair[name] = {"weights": weights.tolist(), "history": history, "coarse": coarse,
                          "held_out": unseen, "abs_gap_m": discrepancy}
            print(seed, name, f"gap {discrepancy:.3f} m, held out {unseen['x_m']:+.3f} m", flush=True)
        results[str(seed)] = pair
    report = {"body": "braced_box", "absolute_gap": "Absolute difference in x between 4 ms and 0.25 ms replays.",
              "success_criterion": "Lower median gap and at least as much median forward travel at 0.25 ms.",
              "methods": {name: {"penalty": penalty, "worst_loss_temperature": temp}
                          for name, (penalty, temp) in methods.items()},
              "step_budget_per_arm": UPDATES * TRAIN_STEPS * sum(TRAIN_RESOLUTIONS),
              "training_timesteps_s": [DT / ratio for ratio in TRAIN_RESOLUTIONS],
              "held_out_timestep_s": DT / TEST_RESOLUTION, "runs": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
