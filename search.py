import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from constants import STEPS
from evaluation import create_assets, evaluate, write_results
from generate import LAYOUTS
from hillclimber import evolve
from motors import TORQUE_LIMIT
from sensors import DATA_DIRECTORY


def main():
    parser = argparse.ArgumentParser(description="Evolve locomotion with independent hill-climbing lineages.")
    parser.add_argument("--body", choices=LAYOUTS, default="quadruped")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--motor-range", type=float, help="neural target range in radians, overriding the body's default")
    parser.add_argument("--cpg-cycles", type=float, default=0.0,
                        help="rhythm cycles per 1000 physics steps, or 0 for torso touch feedback")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIRECTORY / "final-project")
    args = parser.parse_args()
    if args.generations < 0 or args.seed < 0:
        parser.error("Use nonnegative seed and generation values.")
    if args.population < 1 or args.workers < 1:
        parser.error("Population and worker counts must be positive.")
    if args.motor_range is not None and (not isfinite(args.motor_range) or args.motor_range <= 0):
        parser.error("--motor-range must be positive and finite.")
    if not isfinite(args.cpg_cycles) or args.cpg_cycles < 0:
        parser.error("--cpg-cycles must be finite and nonnegative.")

    layout = LAYOUTS[args.body]
    motor_range = layout.motor_range if args.motor_range is None else args.motor_range
    workers = min(args.population, args.workers)
    with TemporaryDirectory(prefix="ludobots-assets-") as directory:
        assets = create_assets(Path(directory), args.body)
        score = partial(evaluate, assets=assets, body=args.body, motor_range=motor_range, cpg_cycles=args.cpg_cycles)
        executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
        with executor as pool:
            map_candidates = pool.map if pool else map

            def evaluate_batch(weights):
                return list(map_candidates(score, weights))

            report = evolve(np.random.default_rng(args.seed), args.population, args.generations, evaluate_batch,
                            layout.weight_shape)
    report.update(
        method="parallel hill climber", seed=args.seed, steps=STEPS, torque_limit=TORQUE_LIMIT, workers=workers,
        body=args.body, motor_range=motor_range, cpg_cycles=args.cpg_cycles,
        fitness="Signed x displacement in metres. Lower is better.",
    )
    write_results(args.output_dir, report)
    print(f"{report['evaluations']} evaluations. Initial {report['initial']['fitness']:+.4f} m; best {report['best']['fitness']:+.4f} m.")


if __name__ == "__main__":
    main()
