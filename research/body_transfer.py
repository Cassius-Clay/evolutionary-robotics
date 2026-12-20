"""Compare three equally budgeted searches and replay frozen controllers across bodies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pybullet as p

from constants import STEPS
from evaluation import create_assets
from hillclimber import evolve as hill_climb
from motors import TORQUE_LIMIT
from research.bullet_studies import BODY, HELD_OUT_CASES, MOTOR_RANGE, NOMINAL_CASE, RHYTHM_CYCLES, Case, run, score
from research.genetic import evolve as genetic_search


REACHES = {"compact": 0.75, "nominal": 1.0, "extended": 1.25}
SEEDS = tuple(range(151, 157))
POPULATION = 8
GENERATIONS = 12


def random_search(generator, population, generations, evaluate_batch, weight_shape):
    samples = generator.uniform(-1, 1, (generations + 1, population, *weight_shape))
    scores = np.asarray([evaluate_batch(batch) for batch in samples])
    batch, slot = np.unravel_index(scores.argmin(), scores.shape)
    return {
        "population": population, "generations": generations, "evaluations": population * (generations + 1),
        "batch_fitness": scores.tolist(),
        "best": {"candidate_id": int(batch * population + slot), "fitness": float(scores[batch, slot]),
                 "weights": samples[batch, slot].tolist()},
    }


METHODS = {"hill_climber": hill_climb, "genetic_algorithm": genetic_search, "random_search": random_search}


def create_study_assets(root, reaches):
    assets = {}
    for name, reach in reaches.items():
        directory = root / name
        directory.mkdir()
        assets[name] = create_assets(directory, BODY, quadruped_reach=reach)
    return assets


def compare_seed(seed, pool, assets):
    trained = {}
    for body, model in assets.items():
        trained[body] = {
            method: run(optimizer, NOMINAL_CASE, seed, POPULATION, GENERATIONS, pool, model)
            for method, optimizer in METHODS.items()
        }
        scores = ", ".join(f"{method} {result['best']['fitness']:+.3f} m" for method, result in trained[body].items())
        print(f"{seed} {body} {scores}", flush=True)

    transfers = {}
    for training_body, controllers in trained.items():
        weights = controllers["genetic_algorithm"]["best"]["weights"]
        transfers[training_body] = {
            target: list(pool.map(partial(score, weights, assets=model), ((case,) for case in HELD_OUT_CASES)))
            for target, model in assets.items()
        }
    return {"training": trained, "frozen_genetic_transfer": transfers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("data/research/body_transfer.json"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker.")

    with TemporaryDirectory(prefix="ludobots-reach-") as folder:
        assets = create_study_assets(Path(folder), REACHES)
        with ProcessPoolExecutor(max_workers=min(args.workers, POPULATION)) as pool:
            runs = {str(seed): compare_seed(seed, pool, assets) for seed in SEEDS}

    report = {
        "reaches_m": REACHES, "population": POPULATION, "generations": GENERATIONS, "seeds": SEEDS,
        "physics_steps": STEPS, "torque_limit": TORQUE_LIMIT, "pybullet_api_version": p.getAPIVersion(),
        "motor_range": MOTOR_RANGE, "cpg_cycles": RHYTHM_CYCLES,
        "fitness": "Signed x displacement in metres. Lower is better.", "case_columns": Case._fields,
        "training_cases": [Case(*row) for row in NOMINAL_CASE],
        "held_out_cases": [Case(*row) for row in HELD_OUT_CASES], "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
