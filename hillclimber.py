from collections.abc import Callable, Sequence

import numpy as np

from generate import WEIGHT_SHAPE


def mutate(parent, generator):
    child = parent.copy()
    sensor = int(generator.integers(parent.shape[0]))
    motor = int(generator.integers(parent.shape[1]))
    child[sensor, motor] = generator.uniform(-1, 1)
    return child, {"sensor": sensor, "motor": motor, "weight": float(child[sensor, motor])}


def evolve(
    generator: np.random.Generator,
    population: int,
    generations: int,
    evaluate_batch: Callable[[Sequence[np.ndarray]], Sequence[float]],
    weight_shape: tuple[int, int] = WEIGHT_SHAPE,
):
    parents = [generator.uniform(-1, 1, weight_shape) for _ in range(population)]
    scores = list(evaluate_batch(parents))
    initial = [
        {"lineage": index + 1, "fitness": scores[index], "weights": parent.tolist()}
        for index, parent in enumerate(parents)
    ]
    history = [{"generation": 0, "parent_fitness": scores.copy()}]

    for generation in range(1, generations + 1):
        children, mutations = zip(*(mutate(parent, generator) for parent in parents))
        child_scores = list(evaluate_batch(children))
        accepted = []
        for index, child_score in enumerate(child_scores):
            improves = child_score < scores[index]
            accepted.append(improves)
            if improves:
                parents[index] = children[index]
                scores[index] = child_score
        history.append({
            "generation": generation, "parent_fitness": scores.copy(),
            "child_fitness": child_scores, "accepted": accepted, "mutations": list(mutations),
        })

    winner = min(range(population), key=scores.__getitem__)
    return {
        "population": population, "generations": generations, "evaluations": population * (generations + 1),
        "initial_population": initial, "history": history, "initial": initial[winner],
        "best": {"lineage": winner + 1, "fitness": scores[winner], "weights": parents[winner].tolist()},
    }
