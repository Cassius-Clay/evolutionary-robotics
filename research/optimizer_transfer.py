"""Replay the nominal-floor optimizer winners on four new floor and yaw pairs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation import create_assets
from research.bullet_studies import BODY, HELD_OUT_CASES, Case, score
from research.timestep_audit import read_results


EVIDENCE = Path(__file__).with_name("evidence")


def transfer(archive, seeds):
    if archive["held_out_cases"]:
        raise ValueError("Use the nominal-floor optimizer experiment as the frozen source.")

    outcomes = {}
    with TemporaryDirectory(prefix="ludobots-optimizer-transfer-") as folder:
        assets = create_assets(Path(folder), BODY)
        for seed in seeds:
            pair = {}
            for method, result in archive["runs"][seed].items():
                winner = result["best"]
                pair[method] = {
                    "training_rollouts": result["physics_evaluations"],
                    "nominal_signed_x_m": score(winner["weights"], archive["training_cases"][method], assets=assets),
                    "held_out_signed_x_m": [score(winner["weights"], (case,), assets=assets) for case in HELD_OUT_CASES],
                }
            outcomes[seed] = pair
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EVIDENCE / "genetic_replication.json.gz")
    parser.add_argument("--output", type=Path, default=Path("data/research/optimizer_transfer.json"))
    args = parser.parse_args()
    archive = read_results(args.input)
    report = {
        "source": args.input.name, "case_columns": Case._fields,
        "held_out_cases": [Case(*row) for row in HELD_OUT_CASES],
        "runs": transfer(archive, archive["runs"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
