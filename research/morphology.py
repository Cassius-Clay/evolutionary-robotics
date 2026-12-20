"""Test whether spring-body rankings change after learning their controllers."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from research.diff_projects import neutral, train
from research.springs import make_body, rollout


HEIGHTS = (0.65, 1.0, 1.35)
TRAIN_STEPS = 620
UPDATES = 60


def with_height(body, scale):
    points = body.position.copy()
    floor_y = points[:, 1].min()
    points[:, 1] = floor_y + (points[:, 1] - floor_y) * scale
    spring_lengths = np.linalg.norm(points[body.edges[:, 1]] - points[body.edges[:, 0]], axis=1)
    return replace(body, position=points, rest_length=spring_lengths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(121, 127)))
    parser.add_argument("--output", type=Path, default=Path("data/research/morphology.json"))
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds.")
    body = make_body("braced_box")
    results = {}
    for seed in args.seeds:
        initial = np.random.default_rng(seed).normal(0, .24, neutral(body).shape)
        shapes = {}
        for scale in HEIGHTS:
            model = with_height(body, scale)
            weights, curve = train(model, initial, steps=TRAIN_STEPS, iterations=UPDATES)
            objective, learned, *_ = rollout(model, weights, steps=TRAIN_STEPS)
            held_out = [rollout(model, weights, steps=TRAIN_STEPS, friction=mu)[1] for mu in (.35, .95)]
            shapes[str(scale)] = {"initial_x_m": curve[0]["signed_x_m"], "initial_loss": curve[0]["loss"], "learned_x_m": learned,
                                  "learned_loss": objective, "held_out_x_m": held_out,
                                  "weights": weights.tolist(), "training": curve}
        results[str(seed)] = shapes
        print(seed, [(shape, round(case['initial_x_m'], 3), round(case['learned_x_m'], 3))
                     for shape, case in shapes.items()], flush=True)
    report = {"height_scales": HEIGHTS, "body": "braced_box", "seed_controls_shared_across_heights": True,
              "updates_per_shape": UPDATES, "steps_per_evaluation": TRAIN_STEPS, "held_out_friction": [.35, .95],
              "initial_body_selection": "Minimize the simulation loss before training.",
              "trained_body_selection": "Minimize training loss after controller learning.", "runs": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
