import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from constants import STEPS
from evaluation import create_assets, evaluate, write_results
from generate import WEIGHT_SHAPE
from motors import TORQUE_LIMIT
from sensors import DATA_DIRECTORY


def main():
    parser = argparse.ArgumentParser(description="Evaluate independent random robot controllers.")
    parser.add_argument("--trials", type=int, default=5, help="number of candidate networks")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIRECTORY / "random-search")
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0:
        parser.error("Use at least one trial and a nonnegative seed.")

    generator = np.random.default_rng(args.seed)
    trials = []
    with TemporaryDirectory(prefix="ludobots-assets-") as directory:
        assets = create_assets(Path(directory))
        for trial in range(1, args.trials + 1):
            weights = generator.uniform(-1, 1, WEIGHT_SHAPE)
            fitness = evaluate(weights, assets=assets)
            trials.append({"trial": trial, "fitness": fitness, "weights": weights.tolist()})
            print(f"Trial {trial:3d}  x travel {fitness:+.4f} m", flush=True)

    best = min(trials, key=lambda trial: trial["fitness"])
    write_results(args.output_dir, {
        "method": "random search", "seed": args.seed, "steps": STEPS, "torque_limit": TORQUE_LIMIT,
        "fitness": "Signed x displacement in metres. Lower is better.",
        "evaluations": len(trials), "trials": trials, "best": best,
    })
    print(f"Best trial {best['trial']}: {best['fitness']:+.4f} m")


if __name__ == "__main__":
    main()
