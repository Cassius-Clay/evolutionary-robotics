import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from constants import STEPS
from evaluation import create_assets, evaluate, write_results
from hillclimber import evolve
from motors import TORQUE_LIMIT
from sensors import DATA_DIRECTORY


def main():
    parser = argparse.ArgumentParser(description="Evolve independent lineages by accepting strictly better mutations.")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--population", type=int, default=5)
    parser.add_argument("--generations", type=int, default=19)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIRECTORY / "parallelhc")
    args = parser.parse_args()
    if args.generations < 0 or args.seed < 0:
        parser.error("Use nonnegative seed and generation values.")
    if args.population < 1 or args.workers < 1:
        parser.error("Population and worker counts must be positive.")

    workers = min(args.population, args.workers)
    with TemporaryDirectory(prefix="ludobots-assets-") as directory:
        assets = create_assets(Path(directory))
        score = partial(evaluate, assets=assets)
        executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
        with executor as pool:
            map_candidates = pool.map if pool else map

            def evaluate_batch(weights):
                return list(map_candidates(score, weights))

            report = evolve(np.random.default_rng(args.seed), args.population, args.generations, evaluate_batch)
    report.update(
        method="parallel hill climber", seed=args.seed, steps=STEPS, torque_limit=TORQUE_LIMIT, workers=workers,
        fitness="Signed x displacement in metres. Lower is better.",
    )
    write_results(args.output_dir, report)
    print(f"{report['evaluations']} evaluations. Initial {report['initial']['fitness']:+.4f} m; best {report['best']['fitness']:+.4f} m.")


if __name__ == "__main__":
    main()
