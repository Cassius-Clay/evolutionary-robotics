"""Evolve a two-sensor differential-drive robot to approach a light."""

import argparse
import json
from pathlib import Path

import numpy as np

from hillclimber import evolve


STEPS = 200
DT = 0.06
TRACK = 0.34
ARRIVAL_RADIUS = 0.30
TRAIN = ((2.5, -1.25), (2.5, -0.65), (2.5, 0), (2.5, 0.65), (2.5, 1.25))
CIRCLE_TRAIN = ((2.5, -2.6), (2.5, -1.3), (2.5, 0), (2.5, 1.3), (2.5, 2.6))
TEST = ((3.0, -2.25), (2.0, -1.65), (2.9, -0.94), (2.2, 0.32), (2.85, 1.72), (3.0, 2.42))
HAND_WIRED = np.array([[0.12, 0.12], [-0.75, 1.35], [1.35, -0.75]])


def targets(cases):
    radius, angle = np.asarray(cases).T
    return np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)


def simulate(weights, cases, *, use_light=True, record=False):
    coefficients = np.asarray(weights, dtype=float)
    if coefficients.ndim != 3 or coefficients.shape[1:] != (3, 2) or not np.isfinite(coefficients).all():
        raise ValueError("Supply one finite 3 × 2 matrix per controller.")
    lights = targets(cases)
    position = np.zeros((len(coefficients), len(lights), 2))
    heading = np.zeros(position.shape[:2])
    distances = np.linalg.norm(position - lights, axis=-1)
    arrival = np.full(distances.shape, STEPS + 1)
    travel_sum = np.zeros_like(distances)
    path = [position.copy()] if record else []
    for step in range(1, STEPS + 1):
        forward = np.stack((np.cos(heading), np.sin(heading)), axis=-1)
        lateral = np.stack((-forward[..., 1], forward[..., 0]), axis=-1)
        nose = position + .16 * forward
        eyes = np.stack((nose + .15 * lateral, nose - .15 * lateral), axis=-2)
        rays = lights[:, None, :] - eyes
        radius = np.sqrt(0.05 + np.sum(rays * rays, axis=-1))
        gaze = np.stack((.82 * forward + .57 * lateral, .82 * forward - .57 * lateral), axis=-2)
        cosine = np.sum(gaze * rays, axis=-1) / radius
        intensity = (0.12 + 0.88 * (0.5 + 0.5 * cosine) ** 2) / (0.35 + radius ** 2)
        if not use_light:
            intensity.fill(0)
        inputs = np.concatenate((np.ones((*heading.shape, 1)), intensity), axis=-1)
        wheel = 0.85 * np.tanh(np.einsum("cni,cij->cnj", inputs, coefficients))
        moving = arrival > STEPS
        turn = DT * (wheel[..., 1] - wheel[..., 0]) / TRACK * moving
        midpoint = heading + turn / 2
        direction = np.stack((np.cos(midpoint), np.sin(midpoint)), axis=-1)
        position += (DT * wheel.mean(axis=-1) * moving)[..., None] * direction
        heading += turn
        distances = np.linalg.norm(position - lights, axis=-1)
        arrival[(distances <= ARRIVAL_RADIUS) & moving] = step
        travel_sum += distances
        if record:
            path.append(position.copy())
    return {"fitness": (distances + .15 * travel_sum / STEPS).mean(axis=1),
            "final_distance": distances, "arrival_step": arrival, "path": np.asarray(path)}


def evaluate(weights, *, use_light=True, record=False):
    run = simulate([weights], TEST, use_light=use_light, record=record)
    result = {"final_distances_m": run["final_distance"][0].tolist(),
              "arrivals": int(np.sum(run["arrival_step"][0] <= STEPS)),
              "arrival_steps": run["arrival_step"][0].tolist()}
    if record:
        result["paths"] = run["path"][:, 0, :, :].transpose(1, 0, 2).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(41, 47)))
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--generations", type=int, default=38)
    parser.add_argument("--train-field", choices=("front", "circle"), default="front")
    parser.add_argument("--output", type=Path, default=Path("data/research/phototaxis.json"))
    args = parser.parse_args()
    if args.population < 1 or args.generations < 0 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive population, nonnegative generations, and distinct nonnegative seeds.")

    training_cases = TRAIN if args.train_field == "front" else CIRCLE_TRAIN

    def score(candidates):
        return simulate(candidates, training_cases)["fitness"].tolist()

    runs = {}
    for seed in args.seeds:
        history = evolve(np.random.default_rng(seed), args.population, args.generations, score, (3, 2))
        winner = history["best"]["weights"]
        runs[str(seed)] = {"training": history, "test": evaluate(winner, record=seed == args.seeds[0]),
                           "blinded_test": evaluate(winner, use_light=False)}
        print(seed, runs[str(seed)]["test"]["arrivals"], "of", len(TEST), "held-out lights", flush=True)
    report = {"train_field": args.train_field, "train_polar_cases": training_cases,
              "test_polar_cases": TEST, "physics_steps": STEPS,
              "arrival_radius_m": ARRIVAL_RADIUS, "timestep_s": DT, "case_columns": ["radius_m", "bearing_rad"],
              "hand_wired_weights": HAND_WIRED.tolist(), "hand_wired_test": evaluate(HAND_WIRED, record=True),
              "fitness": "Mean final light distance plus 0.15 times mean distance along the trajectory.",
              "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
