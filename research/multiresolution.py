"""Train spring robots at one or two timesteps with equal integration budgets."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.diff_projects import adam_step, neutral
from research.springs import DT, make_body, rollout


TRAIN_STEPS = 620
SCHEDULES = {"fixed_4ms": (1,) * 90, "alternating_4ms_2ms": (1, 2) * 30}
TEST_REFINEMENT = 8


def train(body, initial, schedule):
    weights = initial.copy()
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    history = []
    for index, ratio in enumerate(schedule, start=1):
        loss, distance, _, _, gradient = rollout(body, weights, steps=TRAIN_STEPS * ratio, dt=DT / ratio, gradient=True)
        history.append({"update": index, "time_step_s": DT / ratio, "objective": loss, "training_x_m": distance})
        weights, first, second = adam_step(weights, gradient, first, second, index)
    return weights, history


def replay(body, weights, ratio):
    _, distance, position, _, _ = rollout(body, weights, steps=TRAIN_STEPS * ratio, dt=DT / ratio)
    height = position[..., 1].mean(axis=1)
    return {"x_m": distance, "peak_com_y_m": float(height.max()), "end_com_y_m": float(height[-1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(71, 77)))
    parser.add_argument("--output", type=Path, default=Path("data/research/multiresolution.json"))
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds.")
    model = make_body("braced_box")
    durations = {name: TRAIN_STEPS * sum(schedule) for name, schedule in SCHEDULES.items()}
    assert len(set(durations.values())) == 1, durations
    runs = {}
    for seed in args.seeds:
        initial = np.random.default_rng(seed).normal(0, 0.24, neutral(model).shape)
        pair = {"initial_weights": initial.tolist(), "initial_fine": replay(model, initial, TEST_REFINEMENT)}
        for name, schedule in SCHEDULES.items():
            weights, history = train(model, initial, schedule)
            coarse, fine = replay(model, weights, 1), replay(model, weights, TEST_REFINEMENT)
            pair[name] = {"final_weights": weights.tolist(), "history": history,
                          "coarse": coarse, "held_out_fine": fine, "drop_m": coarse["x_m"] - fine["x_m"]}
            print(seed, name, f"coarse {coarse['x_m']:+.3f} m, fine {fine['x_m']:+.3f} m", flush=True)
        runs[str(seed)] = pair
    report = {"body": "braced_box", "training_integration_steps": durations,
              "updates": {name: len(schedule) for name, schedule in SCHEDULES.items()},
              "simulated_duration_s": TRAIN_STEPS * DT, "held_out_timestep_s": DT / TEST_REFINEMENT,
              "selection": "Replay the final updated controller. No test-based selection.", "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
