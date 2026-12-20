"""Run the local DiffLudobots projects, from passive springs through gradient training."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from research.springs import DT, GRAVITY, VELOCITY_DECAY, make_body, rollout


def neutral(body):
    return np.zeros((len(body.edges), 5))


def describe(body, weights, *, steps, frequency=2.25, friction=0.65, include_trajectory=False):
    loss, travel, positions, commands, _ = rollout(body, weights, steps=steps, frequency=frequency, friction=friction)
    result = {"loss": loss, "signed_x_m": travel, "start_com_m": positions[0].mean(axis=0).tolist(),
              "end_com_m": positions[-1].mean(axis=0).tolist(), "weights": weights.tolist()}
    if include_trajectory:
        result.update(positions_m=positions[::4].tolist(), actuation=commands[::4].tolist(), stride=4)
    return result


def check_gradient(body, weights, steps):
    generator = np.random.default_rng(520)
    gradient = rollout(body, weights, steps=steps, gradient=True)[-1]
    epsilon = 1e-5
    comparisons = []
    for _ in range(6):
        direction = generator.normal(size=weights.shape)
        direction /= np.linalg.norm(direction)
        high = rollout(body, weights + epsilon * direction, steps=steps)[0]
        low = rollout(body, weights - epsilon * direction, steps=steps)[0]
        estimate = (high - low) / (2 * epsilon)
        analytic = float(np.sum(gradient * direction))
        np.testing.assert_allclose(analytic, estimate, atol=2e-6, rtol=0.0002)
        comparisons.append({"analytic": analytic, "central_difference": float(estimate)})
    return comparisons


def one_step(body, weights, steps):
    loss, _, _, _, slope = rollout(body, weights, steps=steps, gradient=True)
    direction = slope / max(1.0, float(np.linalg.norm(slope)))
    for attempt in range(15):
        rate = .20 / 2 ** attempt
        next_weights = weights - rate * direction
        improved = rollout(body, next_weights, steps=steps)[0]
        if improved < loss:
            return next_weights, {"initial_loss": loss, "new_loss": improved, "step_size": rate,
                                  "forward_evaluations": 2 + attempt, "backward_evaluations": 1}
    raise RuntimeError("A line search could not improve this starting controller.")


def adam_step(weights, gradient, first, second, step):
    gradient = gradient / max(1.0, np.linalg.norm(gradient) / 2.0)
    first = .9 * first + .1 * gradient
    second = .999 * second + .001 * gradient ** 2
    direction = (first / (1 - .9 ** step)) / (np.sqrt(second / (1 - .999 ** step)) + 1e-8)
    return np.clip(weights - .035 * direction, -3.0, 3.0), first, second


def train(body, weights, *, steps, iterations):
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    best_loss = float("inf")
    best_weights = weights.copy()
    scores = []
    for iteration in range(iterations + 1):
        loss, distance, _, _, gradient = rollout(body, weights, steps=steps, gradient=iteration < iterations)
        if not np.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at iteration {iteration}.")
        scores.append({"iteration": iteration, "loss": loss, "signed_x_m": distance})
        if loss < best_loss:
            best_loss, best_weights = loss, weights.copy()
        if gradient is None:
            break
        weights, first, second = adam_step(weights, gradient, first, second, iteration + 1)
    return best_weights, scores


def passive_projects(steps):
    falling = make_body("free_fall")
    free_steps = 85
    _, _, falling_positions, _, _ = rollout(falling, neutral(falling), steps=free_steps, floor_stiffness=0.0)
    index = np.arange(1, free_steps + 1)
    exact_steps = falling.position[0, 1] - GRAVITY * DT ** 2 * np.cumsum((1 - VELOCITY_DECAY ** index) / (1 - VELOCITY_DECAY))
    np.testing.assert_allclose(falling_positions[1:, 0, 1], exact_steps, atol=2e-12, rtol=0)
    setup = {"timestep_s": DT, "initial_height_m": float(falling.position[0, 1]),
             "height_at_step_85_m": float(falling_positions[-1, 0, 1]),
             "max_abs_reference_error_m": float(max(abs(falling_positions[1:, 0, 1] - exact_steps)))}
    bodies = {}
    for name in ("single_spring", "box", "braced_box"):
        body = make_body(name)
        initial_jostle = body.position.copy()
        initial_jostle[-1, 0] += .12
        perturbed = replace(body, position=initial_jostle)
        run = describe(perturbed, neutral(body), steps=steps, include_trajectory=True)
        run.update(edges=body.edges.tolist(), nodes=len(body.position))
        bodies[name] = run
    return setup, bodies


def manual_project(body, steps):
    variants = {}
    for index, phase in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
        weights = neutral(body)
        weights[1, 1] = .9
        weights[2, 1:3] = .9 * np.array([np.cos(phase), np.sin(phase)])
        weights[4, 1:3] = -.50 * weights[2, 1:3]
        weights[5, 2] = -.6
        variants[str(index)] = describe(body, weights, steps=steps)
        variants[str(index)]["right_spring_phase_rad"] = float(phase)
    best = min(variants, key=lambda label: variants[label]["loss"])
    return {"neutral": describe(body, neutral(body), steps=steps), "phase_sweep": variants, "winner": best,
            "replay": describe(body, np.asarray(variants[best]["weights"]), steps=steps, include_trajectory=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=620)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[51, 52, 53, 54, 55, 56])
    parser.add_argument("--output", type=Path, default=Path("data/research/diff_projects.json"))
    args = parser.parse_args()
    if args.steps < 60 or args.iterations < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least 60 steps, positive iterations, and distinct nonnegative seeds.")

    setup, passive = passive_projects(args.steps)
    box = make_body("braced_box")
    manual = manual_project(box, args.steps)
    random_brain = np.random.default_rng(args.seeds[0]).normal(0, 0.24, neutral(box).shape)
    neural = describe(box, random_brain, steps=args.steps, include_trajectory=True)
    grad_checks = check_gradient(box, random_brain, min(args.steps, 360))
    one, update = one_step(box, random_brain, args.steps)
    update["replay"] = describe(box, one, steps=args.steps, include_trajectory=True)
    trained = {}
    for name in ("braced_box", "worm"):
        model = make_body(name)
        runs = {}
        for seed in args.seeds:
            initial = np.random.default_rng(seed).normal(0, 0.24, neutral(model).shape)
            winner, curves = train(model, initial, steps=args.steps, iterations=args.iterations)
            finished = describe(model, winner, steps=args.steps, include_trajectory=seed == args.seeds[0])
            held_out = [describe(model, winner, steps=args.steps, friction=value)["signed_x_m"] for value in (.35, .95)]
            runs[str(seed)] = {"history": curves, "winner": finished, "held_out_signed_x_m": held_out}
            print(name, seed, f"{curves[0]['signed_x_m']:+.3f} m to {finished['signed_x_m']:+.3f} m", flush=True)
        trained[name] = {"edges": model.edges.tolist(), "runs": runs}

    results = {"A_setup": setup, "B_passive_springs": passive, "C_actuation": manual, "D_neural_control": neural,
               "E_gradients": {"directional_checks": grad_checks, "single_update": update, "trained_bodies": trained,
                               "held_out_friction": [.35, .95], "forward_evaluations": args.iterations + 1,
                               "backward_evaluations": args.iterations},
               "steps": args.steps, "rhythm_hz": 2.25, "training_friction": .65}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
