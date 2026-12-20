import argparse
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
    parser = argparse.ArgumentParser(description="Evolve one controller by accepting strictly better mutations.")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIRECTORY / "hillclimber")
    args = parser.parse_args()
    if args.generations < 0 or args.seed < 0:
        parser.error("Use nonnegative seed and generation values.")

    with TemporaryDirectory(prefix="ludobots-assets-") as directory:
        assets = create_assets(Path(directory))
        score = partial(evaluate, assets=assets)

        def evaluate_batch(weights):
            return list(map(score, weights))

        report = evolve(np.random.default_rng(args.seed), 1, args.generations, evaluate_batch)
    report.update(
        method="hill climber", seed=args.seed, steps=STEPS, torque_limit=TORQUE_LIMIT,
        fitness="Signed x displacement in metres. Lower is better.",
    )
    write_results(args.output_dir, report)
    print(f"{report['evaluations']} evaluations. Initial {report['initial']['fitness']:+.4f} m; best {report['best']['fitness']:+.4f} m.")


if __name__ == "__main__":
    main()
