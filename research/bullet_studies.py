import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import radians
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import pybullet as p

from constants import STEPS
from evaluation import create_assets, evaluate
from generate import LAYOUTS
from hillclimber import evolve as hill_climb
from motors import TORQUE_LIMIT
from research.genetic import evolve as genetic_search


BODY = "quadruped"
MOTOR_RANGE = 0.2
RHYTHM_CYCLES = 8.0
NOMINAL_CASE = ((0.5, 0.0),)
FIXED_TRAIN_CASES = ((0.5, -6.0), (0.5, 0.0), (0.5, 6.0))
VARIED_TRAIN_CASES = ((0.25, -6.0), (0.5, 0.0), (0.9, 6.0))
HELD_OUT_CASES = ((0.15, 0.0), (0.36, 9.0), (0.72, -9.0), (1.15, 0.0))
FAULT_TRAIN_CASES = ((0.5, -6.0, "Front", 450), (0.5, 0.0), (0.5, 6.0, "Back", 450))
FAULT_TEST_CASES = ((0.5, 0.0, "Left", 300), (0.5, 0.0, "Right", 300), (0.5, 0.0, "Left", 600), (0.5, 0.0, "Right", 600))
DELAY_TRAIN_CASES = ((0.5, -6.0, None, 500, 0), (0.5, 0.0, None, 500, 4), (0.5, 6.0, None, 500, 12))
DELAY_TEST_CASES = tuple((0.5, 0.0, None, 500, delay) for delay in (2, 8, 20, 30))


class Case(NamedTuple):
    friction: float
    yaw: float
    disabled_leg: str | None = None
    disable_after: int = 500
    sensor_delay: int = 0


def score(weights, cases, *, assets):
    distances = [
        evaluate(weights, assets=assets, body=BODY, motor_range=MOTOR_RANGE, cpg_cycles=RHYTHM_CYCLES,
                 floor_friction=case.friction, start_yaw=radians(case.yaw), disabled_leg=case.disabled_leg,
                 disable_after=case.disable_after, sensor_delay=case.sensor_delay)
        for case in (Case(*row) for row in cases)
    ]
    return float(np.mean(distances))


def run(method, cases, seed, population, generations, pool, assets):
    evaluate_candidate = partial(score, assets=assets, cases=cases)

    def evaluate_batch(weights):
        return list(pool.map(evaluate_candidate, weights))

    results = method(np.random.default_rng(seed), population, generations, evaluate_batch,
                     LAYOUTS[BODY].weight_shape)
    results["physics_evaluations"] = results["evaluations"] * len(cases)
    return results


def study_config(name):
    if name == "genetic":
        return {"hill_climber": (hill_climb, NOMINAL_CASE), "genetic_algorithm": (genetic_search, NOMINAL_CASE)}, ()
    if name == "terrain":
        return {"fixed_floor": (hill_climb, FIXED_TRAIN_CASES), "varied_floor": (hill_climb, VARIED_TRAIN_CASES)}, HELD_OUT_CASES
    if name == "crossover":
        return {"mutation_only": (partial(genetic_search, crossover=False), NOMINAL_CASE),
                "crossover": (genetic_search, NOMINAL_CASE)}, ()
    if name == "latency_training":
        return {"live_training": (hill_climb, FIXED_TRAIN_CASES),
                "delayed_training": (hill_climb, DELAY_TRAIN_CASES)}, DELAY_TEST_CASES
    return {"healthy_training": (hill_climb, FIXED_TRAIN_CASES),
            "fault_training": (hill_climb, FAULT_TRAIN_CASES)}, FAULT_TEST_CASES


def main():
    parser = argparse.ArgumentParser(description="Run matched-budget quadruped experiments in PyBullet.")
    parser.add_argument("study", choices=("genetic", "terrain", "damage", "crossover", "latency_training"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(21, 27)))
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.population < 2 or args.workers < 1 or args.generations < 0 or min(args.seeds) < 0:
        parser.error("Use at least two individuals and positive workers. Seeds and generations are nonnegative.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide each seed once.")
    output = args.output or Path("data/research") / f"{args.study}.json"
    config, held_out = study_config(args.study)
    results = {}
    with TemporaryDirectory(prefix="ludobots-studies-") as folder:
        assets = create_assets(Path(folder), BODY)
        with ProcessPoolExecutor(max_workers=min(args.workers, args.population)) as pool:
            for seed in args.seeds:
                pair = {}
                for name, (method, cases) in config.items():
                    trial = run(method, cases, seed, args.population, args.generations, pool, assets)
                    if held_out:
                        winner = trial["best"]["weights"]
                        trial["held_out_signed_x"] = list(pool.map(
                            partial(score, winner, assets=assets), ((case,) for case in held_out),
                        ))
                        if args.study in ("damage", "latency_training"):
                            trial["healthy_replay_signed_x"] = score(winner, NOMINAL_CASE, assets=assets)
                    pair[name] = trial
                    print(seed, name, f"{trial['best']['fitness']:+.4f} m", flush=True)
                results[str(seed)] = pair

    report = {
        "study": args.study, "body": BODY, "motor_range": MOTOR_RANGE, "cpg_cycles": RHYTHM_CYCLES,
        "physics_steps": STEPS, "torque_limit": TORQUE_LIMIT, "pybullet_api_version": p.getAPIVersion(),
        "fitness": "Mean signed x displacement across the specified cases. Lower is better.",
        "case_columns": Case._fields,
        "training_cases": {name: [Case(*row) for row in cases] for name, (_method, cases) in config.items()},
        "held_out_cases": [Case(*row) for row in held_out], "runs": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
