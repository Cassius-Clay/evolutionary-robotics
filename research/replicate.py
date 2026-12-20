"""Re-run the evidence checks used in the evolutionary robotics handoff."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluation import create_assets, evaluate
from generate import write_dense_brain
from research.body_transfer import create_study_assets
from research.bullet_studies import BODY, MOTOR_RANGE, RHYTHM_CYCLES, score
from research.diff_projects import check_gradient
from research.feedback import CASES as FEEDBACK_CASES, replay as feedback_replay
from research.morphology import TRAIN_STEPS as MORPHOLOGY_STEPS, with_height
from research.multiresolution import TEST_REFINEMENT, replay
from research.optimizer_transfer import transfer as optimizer_transfer
from research.phototaxis import TEST, TRAIN, evaluate as evaluate_light
from research.springs import make_body, rollout
from research.timestep_audit import audit, read_results


def verify_bullet(directory):
    setup = (
        ("genetic", "26", "genetic_algorithm"),
        ("terrain", "36", "varied_floor"),
        ("damage", "61", "fault_training"),
        ("crossover", "84", "mutation_only"),
        ("latency_training", "92", "delayed_training"),
        ("genetic_replication", "131", "genetic_algorithm"),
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
        latency = read_results(directory / "latency.json.gz")
        genetic = read_results(directory / "genetic.json.gz")
        candidate = genetic["runs"]["26"]["genetic_algorithm"]["best"]["weights"]
        received = [evaluate(candidate, assets=assets, body=BODY, motor_range=MOTOR_RANGE,
                             cpg_cycles=RHYTHM_CYCLES, floor_friction=.5, sensor_delay=lag)
                    for lag in latency["delay_steps"]]
        np.testing.assert_allclose(received, latency["signed_x_by_seed_and_method_m"]["26"]["genetic_algorithm"],
                                   rtol=0, atol=2e-7)
        print("Sensor latency: all five delays for the seed-26 genetic winner reproduced.")
        feedback = read_results(directory / "feedback.json.gz")
        brain = Path(folder) / "feedback-verification.nndf"
        write_dense_brain(brain, candidate, body=BODY)
        _, commands = feedback_replay(assets, brain, *FEEDBACK_CASES["nominal"])
        known = feedback["runs"]["26"]["genetic_algorithm"]["slippery"]
        live = feedback_replay(assets, brain, *FEEDBACK_CASES["slippery"])[0]
        taped = feedback_replay(assets, brain, *FEEDBACK_CASES["slippery"], commands=commands)[0]
        np.testing.assert_allclose((live, taped), (known["feedback"], known["command_tape"]), rtol=0, atol=2e-7)
        print("Feedback: matched command timing and reproduced the slippery-floor comparison.")


def verify_body_transfer(directory):
    report = read_results(directory / "body_transfer.json.gz")
    budget = report["population"] * (report["generations"] + 1)
    for trial in report["runs"].values():
        for candidates in trial["training"].values():
            assert {result["physics_evaluations"] for result in candidates.values()} == {budget}
            initial = candidates["genetic_algorithm"]["history"][0]["parent_fitness"]
            np.testing.assert_allclose(candidates["hill_climber"]["history"][0]["parent_fitness"], initial, atol=2e-7, rtol=0)
            np.testing.assert_allclose(candidates["random_search"]["batch_fitness"][0], initial, atol=2e-7, rtol=0)

    seed = str(report["seeds"][0])
    nominated = report["runs"][seed]
    with TemporaryDirectory(prefix="ludobots-reach-replication-") as folder:
        assets = create_study_assets(Path(folder), report["reaches_m"])
        for body, candidates in nominated["training"].items():
            for candidate in candidates.values():
                best = candidate["best"]
                actual = score(best["weights"], report["training_cases"], assets=assets[body])
                np.testing.assert_allclose(actual, best["fitness"], atol=2e-7, rtol=0)
            weights = candidates["genetic_algorithm"]["best"]["weights"]
            for target, expected in nominated["frozen_genetic_transfer"][body].items():
                actual = [score(weights, (case,), assets=assets[target]) for case in report["held_out_cases"]]
                np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)
    print(f"Quadruped reach, seed {seed}: shared starts, matched budgets, and nine transfer cells verified.")


def verify_optimizer_transfer(directory):
    report = read_results(directory / "optimizer_transfer.json.gz")
    archive = read_results(directory / "genetic_replication.json.gz")
    assert report["runs"].keys() == archive["runs"].keys()
    reruns = optimizer_transfer(archive, report["runs"])
    for seed, pair in reruns.items():
        for method, actual in pair.items():
            expected = report["runs"][seed][method]
            assert actual["training_rollouts"] == expected["training_rollouts"] == 104
            nominal = archive["runs"][seed][method]["best"]["fitness"]
            np.testing.assert_allclose(actual["nominal_signed_x_m"], nominal, atol=2e-7, rtol=0)
            np.testing.assert_allclose(actual["held_out_signed_x_m"], expected["held_out_signed_x_m"], atol=2e-7, rtol=0)
    print("Optimizer transfer: 20 original-condition and 80 held-out rollouts reproduced.")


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
    mixed = read_results(directory / "multiresolution.json.gz")
    assert len(set(mixed["training_integration_steps"].values())) == 1
    for name in mixed["updates"]:
        result = mixed["runs"]["71"][name]
        fine = replay(make_body("braced_box"), result["final_weights"], TEST_REFINEMENT)
        np.testing.assert_allclose(fine["x_m"], result["held_out_fine"]["x_m"], rtol=0, atol=2e-7)
    print("Mixed-resolution training: integration budgets and held-out replays verified.")
    for study, seed in (("resolution_penalty", "101"), ("worst_resolution", "111")):
        agreement = read_results(directory / f"{study}.json.gz")
        for result in agreement["runs"][seed].values():
            unseen = replay(make_body("braced_box"), result["weights"], 16)
            np.testing.assert_allclose(unseen["x_m"], result["held_out"]["x_m"], rtol=0, atol=2e-7)
        print(f"{study}: held-out 0.25 ms replays verified.")
    morphology = read_results(directory / "morphology.json.gz")
    scaled = with_height(make_body("braced_box"), 1.35)
    learned = morphology["runs"]["121"]["1.35"]
    losses = [rollout(scaled, learned["weights"], steps=MORPHOLOGY_STEPS, friction=mu)[1]
              for mu in morphology["held_out_friction"]]
    np.testing.assert_allclose(losses, learned["held_out_x_m"], rtol=0, atol=2e-7)
    print("Morphology: held-out friction replays verified for the taller seed-121 frame.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).with_name("evidence"))
    args = parser.parse_args()
    verify_bullet(args.evidence)
    verify_body_transfer(args.evidence)
    verify_optimizer_transfer(args.evidence)
    verify_phototaxis(args.evidence)
    verify_differentiation(args.evidence)


if __name__ == "__main__":
    main()
