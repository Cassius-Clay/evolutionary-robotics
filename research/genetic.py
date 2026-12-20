from collections.abc import Callable, Sequence

import numpy as np

from hillclimber import mutate


def evolve(generator: np.random.Generator, population: int, generations: int,
           evaluate_batch: Callable[[Sequence[np.ndarray]], Sequence[float]], weight_shape: tuple[int, int],
           *, crossover=True):
    parents = generator.uniform(-1, 1, (population, *weight_shape))
    fitness = np.asarray(evaluate_batch(parents))
    if not np.isfinite(fitness).all():
        raise ValueError("The evaluator returned a nonfinite fitness.")
    initial_fitness = fitness.tolist()
    history = [{"generation": 0, "parent_fitness": initial_fitness}]
    candidate_ids = np.arange(population)

    for generation in range(1, generations + 1):
        tournament = generator.integers(population, size=(population, 2, 3))
        winning_slots = fitness[tournament].argmin(axis=2)[..., None]
        pairs = np.take_along_axis(tournament, winning_slots, axis=2).squeeze(axis=2)
        mask = generator.random((population, *weight_shape)) < 0.5
        recombined = np.where(mask, parents[pairs[:, 0]], parents[pairs[:, 1]]) if crossover else parents[pairs[:, 0]]
        children, mutations = zip(*(mutate(child, generator) for child in recombined))
        child_fitness = np.asarray(evaluate_batch(children))
        if not np.isfinite(child_fitness).all():
            raise ValueError("The evaluator returned a nonfinite fitness.")
        ancestry = candidate_ids[pairs]
        child_ids = np.arange(generation * population, (generation + 1) * population)
        combined_fitness = np.concatenate((fitness, child_fitness))
        selected = np.argsort(combined_fitness, kind="stable")[:population]
        parents = np.concatenate((parents, children))[selected]
        candidate_ids = np.concatenate((candidate_ids, child_ids))[selected]
        fitness = combined_fitness[selected]
        history.append({
            "generation": generation, "parent_fitness": fitness.tolist(), "child_fitness": child_fitness.tolist(),
            "parent_ids": ancestry.tolist(), "selected_ids": candidate_ids.tolist(), "mutations": list(mutations),
        })

    winner = int(fitness.argmin())
    return {
        "population": population, "generations": generations, "evaluations": population * (generations + 1),
        "initial_best": min(initial_fitness), "history": history,
        "best": {"candidate_id": int(candidate_ids[winner]), "fitness": float(fitness[winner]),
                 "weights": parents[winner].tolist()},
    }
