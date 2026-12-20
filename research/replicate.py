"""Re-run the evidence checks used in the evolutionary robotics handoff."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluation import create_assets
from research.bullet_studies import BODY, score
from research.diff_projects import check_gradient
from research.phototaxis import TEST, TRAIN, evaluate as evaluate_light
from research.springs import make_body, rollout
from research.timestep_audit import audit, read_results


def verify_bullet(directory):
    setup = (
        ("genetic", "26", "genetic_algorithm"),
        ("terrain", "36", "varied_floor"),
        ("damage", "61", "fault_training"),
    )
    with TemporaryDirectory(prefix="ludobots-replication-") as folder:
        assets = create_assets(Path(folder), BODY)
        for study, seed, treatment in setup:
            report = read_results(directory / f"{study}.json.gz")
            for pair in report["runs"].values():
                budgets = {trial["physics_evaluations"] for trial in pair.values()}
                assert len(budgets) == 1, (study, budgets)
                for trial in pair.values():
                    curve = [min(row["parent_fitness"]) for row in trial["history"]]
                    assert np.all(np.diff(curve) <= 0), (study, curve)
                    assert min(curve) == trial["best"]["fitness"]
            result = report["runs"][seed][treatment]
            winner = result["best"]["weights"]
            actual = score(winner, report["training_cases"][treatment], assets=assets)
            np.testing.assert_allclose(actual, result["best"]["fitness"], rtol=0, atol=2e-7)
            if report["held_out_cases"]:
                transfer = [score(winner, (case,), assets=assets) for case in report["held_out_cases"]]
                np.testing.assert_allclose(transfer, result["held_out_signed_x"], rtol=0, atol=2e-7)
            print(f"{study}, seed {seed}: {actual:+.6f} m. Matched budget and replay verified.")


def verify_phototaxis(directory):
    assert not set(TRAIN).intersection(TEST)
    for name in ("phototaxis", "phototaxis_circle"):
        report = read_results(directory / f"{name}.json.gz")
        for seed, case in report["runs"].items():
            winner = case["training"]["best"]["weights"]
            actual = evaluate_light(winner)
            np.testing.assert_allclose(actual["final_distances_m"], case["test"]["final_distances_m"], rtol=0, atol=1e-9)
            assert actual["arrivals"] == case["test"]["arrivals"], seed
            blinded = evaluate_light(winner, use_light=False)
            assert blinded["arrivals"] == case["blinded_test"]["arrivals"], seed
        print(f"{name}: all held-out light and blinded replays verified.")


def verify_differentiation(directory):
    graduate = read_results(directory / "diff_projects.json.gz")
    gradients = check_gradient(make_body("braced_box"), np.array(graduate["D_neural_control"]["weights"]),
                               min(360, graduate["steps"]))
    records = graduate["E_gradients"]["trained_bodies"]
    for name, group in records.items():
        for seed, run in group["runs"].items():
            body = make_body(name)
            loss, distance, *_ = rollout(body, run["winner"]["weights"], steps=graduate["steps"])
            assert loss < run["history"][0]["loss"], (name, seed)
            np.testing.assert_allclose(distance, run["winner"]["signed_x_m"], rtol=0, atol=2e-7)
    saved = read_results(directory / "timestep_audit.json.gz")
    recreated = audit(graduate, (1, 2, 4, 8))
    for name, group in recreated.items():
        for seed, trial in group.items():
            np.testing.assert_allclose([case["x_m"] for case in trial], [case["x_m"] for case in saved[name][seed]],
                                       rtol=0, atol=2e-7)
    maximum_error = max(abs(row["analytic"] - row["central_difference"]) for row in gradients)
    print(f"DiffLudobots: directional gradient error ≤ {maximum_error:.2g}. Training and finer-step replays verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).with_name("evidence"))
    args = parser.parse_args()
    verify_bullet(args.evidence)
    verify_phototaxis(args.evidence)
    verify_differentiation(args.evidence)


if __name__ == "__main__":
    main()
