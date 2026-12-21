"""Reconstruct all four searches, replay sampled PyBullet outcomes and export verified CSVs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from hashlib import sha256
from importlib import import_module
import json
from math import ceil, isclose, isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TASKS = ("burrower", "acrobat", "scavenger", "amphibian")
SEEDS = (101, 211, 307, 419, 523)
POPULATION = 48
ELITES = 4
GENERATIONS = 60
CHILDREN = POPULATION - ELITES
EXTRA = GENERATIONS * CHILDREN
TOLERANCE = 1e-8


OUTCOMES = {
    "burrower": "tail_x_m",
    "acrobat": "gaps_cleared",
    "scavenger": "delivered",
    "amphibian": "distance_m",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric_match(stored, observed, label):
    if isinstance(observed, (bool, np.bool_)):
        require(isinstance(stored, bool) and stored == bool(observed), f"{label} boolean mismatch")
        return
    require(not isinstance(stored, bool) and isfinite(observed) and isclose(
        stored, observed, rel_tol=0, abs_tol=TOLERANCE
    ), f"{label} expected {stored}, replayed {observed}")


def stored_score(row, label):
    require(isfinite(row["score"]) and isinstance(row["metrics"]["success"], bool),
            f"{label} malformed outcome")
    return row["score"]


def check_movie(scene, fps, label):
    """Inspect poses, allowing an extra terminal sample between regular frame times."""
    frames, focus, duration = scene["frames"], scene["focus"], scene["duration"]
    require(isfinite(duration) and duration >= 0, f"{label} movie duration")
    require(len(frames) == len(focus) == 1 + ceil(duration * fps - 1e-8),
            f"{label} movie sampling")
    require(np.asarray(focus).shape == (len(frames), 3) and np.isfinite(focus).all(),
            f"{label} movie focus")
    dimensions = {"sphere": 1, "cylinder": 2, "box": 3}
    for frame in frames:
        require(len(frame) > 0, f"{label} empty frame")
        for kind, pos, quat, size, role in frame:
            valid = (len(pos) == 3 and len(quat) == 4 and len(size) == dimensions[kind]
                     and all(map(isfinite, (*pos, *quat, *size))) and bool(role))
            if not valid:
                raise ValueError(f"{label} malformed shape")


def replay(module, row, result, label):
    """Test the scored and filmed modes separately against the saved outcome."""
    for record in (False, True):
        name = f"{label} case {result['case']} record={record}"
        score, metrics, scene = module.simulate(np.array(row["genes"]), case=result["case"], record=record)
        numeric_match(result["score"], score, f"{name} score")
        require("success" in metrics and metrics.keys() == result["metrics"].keys(), f"{name} metrics")
        for key, value in metrics.items():
            numeric_match(result["metrics"][key], value, f"{name} {key}")
        if record:
            check_movie(scene, module.FPS, name)


def sampled_checks(module, archive, ancestry, control, label):
    winners = {"evolved": archive["evolved"][ancestry[-1]], "uniform": control}
    selected = np.linspace(0, len(ancestry) - 1, 6).round().astype(int)
    checkpoints = [ancestry[i] for i in selected]
    leaders = {g["generation"]: g["best"] for g in archive["generations"][::8]}
    # Use an independent stream for six extra controls beyond the shared founders.
    rng = np.random.default_rng(100_000 + archive["seed"])
    random_ids = sorted(int(i) + POPULATION for i in rng.choice(EXTRA, 6, replace=False))
    ids = {"evolved": set(checkpoints) | set(leaders.values()), "uniform": set(random_ids)}
    ids["evolved" if control["id"] < POPULATION else "uniform"].add(control["id"])
    require(set(archive["tests"]) == set(winners), f"{label} shifted test methods")
    for method, winner in winners.items():
        for index in sorted(ids[method]):
            offset = POPULATION if method == "uniform" else 0
            candidate = archive[method][index - offset]
            replay(module, candidate, candidate, f"{label} {method} ID {index}")
        tests = archive["tests"][method]
        require([test["case"] for test in tests] == [1, 2], f"{label} {method} shifted cases")
        for test in tests:
            replay(module, winner, test, f"{label} {method} winner ID {winner['id']}")
    n = sum(map(len, ids.values()))
    return {
        "checkpoint_ids": checkpoints, "leader_ids_by_generation": leaders,
        "sampled_uniform_ids": random_ids, "training_cases_checked": n,
        "shifted_cases_checked": 4, "simulation_calls": 2 * (n + 4),
    }


def offspring(rng, parent, generation):
    """Replay the specified random draws, independently of the production search code."""
    size = len(parent)
    change = rng.random(size) < min(1.0, max(0.18, 2 / size))
    if not np.any(change):
        change[rng.integers(size)] = True
    n = np.count_nonzero(change)
    sigma = 0.17 + (0.035 - 0.17) * (generation - 1) / 59
    offsets = rng.normal(0.0, sigma, n)
    proposed = parent[change] + offsets
    bounded = 1.0 - np.abs(1.0 - np.mod(proposed, 2.0))
    redraw = rng.random(n) < 0.08
    bounded[redraw] = rng.random(np.count_nonzero(redraw))
    result = parent.copy()
    result[change] = bounded
    return result


def check_genes(row, index, genes, label):
    require(row["id"] == index, f"{label} incorrect ID")
    observed = np.asarray(row["genes"], dtype=float)
    require(genes.shape == observed.shape and np.all((observed >= 0) & (observed <= 1))
            and np.array_equal(observed, genes), f"{label} genotype mismatch")


def verify_run(module, task, run, featured):
    seed = run["seed"]
    raw = (RESULTS / task / f"{seed}.json.gz").read_bytes()
    archive = json.loads(gzip.decompress(raw))
    label = f"{task} seed {seed}"
    require(archive["task"] == task and archive["seed"] == seed, f"{label} archive ID")
    evolved, uniform = archive["evolved"], archive["uniform"]
    require(len(evolved) == POPULATION + EXTRA and len(uniform) == EXTRA, f"{label} evaluation budget")
    require(len(archive["generations"]) == GENERATIONS + 1, f"{label} generation count")

    rng = np.random.default_rng(seed)
    genes = list(rng.random((POPULATION, module.DIM)))
    scores = []
    require(len(run["curve"]) == len(run["population_median"]) == len(run["population_successes"])
            == GENERATIONS + 1, f"{label} summary dimensions")
    population = []
    first_success = None
    for gen in range(GENERATIONS + 1):
        start = len(scores)
        cohort_size = CHILDREN if gen else POPULATION
        for index in range(start, start + cohort_size):
            row = evolved[index]
            name = f"{label} evolved {index}"
            parent = -1
            if gen:
                contestants = rng.choice(POPULATION, 3, replace=False)
                parent = population[min(contestants)]
                genes.append(offspring(rng, genes[parent], gen))
            check_genes(row, index, genes[index], name)
            require(row["parent"] == parent and row["birth"] == gen, f"{name} wrong ancestry")
            require(row["case"] == 0, f"{name} training case")
            scores.append(stored_score(row, name))
            if first_success is None and row["metrics"]["success"]:
                first_success = gen
        contenders = population[:ELITES] + list(range(start, len(scores)))
        population = sorted(contenders, key=lambda i: (-scores[i], i))
        expected = archive["generations"][gen]
        require(expected["generation"] == gen and expected["population"] == population
                and expected["best"] == population[0], f"{label} generation {gen} ranking mismatch")

        midpoint = POPULATION // 2
        median = (scores[population[midpoint - 1]] + scores[population[midpoint]]) / 2
        completions = sum(evolved[i]["metrics"]["success"] for i in population)
        numeric_match(expected["best_score"], scores[population[0]], f"{label} best score at {gen}")
        numeric_match(expected["median"], median, f"{label} population median at {gen}")
        numeric_match(run["curve"][gen], scores[population[0]], f"{label} summary score at {gen}")
        numeric_match(run["population_median"][gen], median, f"{label} summary median at {gen}")
        require(expected["completions"] == completions == run["population_successes"][gen],
                f"{label} completion count at {gen}")

    require(first_success == run["first_success"], f"{label} first completion mismatch")
    baseline = np.random.default_rng(seed + 50000).random((EXTRA, module.DIM))
    baseline_scores = scores[:POPULATION]
    for index, (vector, row) in enumerate(zip(baseline, uniform, strict=True), POPULATION):
        name = f"{label} uniform {index}"
        check_genes(row, index, vector, name)
        require(row["birth"] == (index - POPULATION) // CHILDREN + 1 and row["case"] == 0,
                f"{name} wrong birth or case")
        baseline_scores.append(stored_score(row, name))

    best_uniform = int(np.argmax(baseline_scores))
    control = (evolved[best_uniform] if best_uniform < POPULATION
               else uniform[best_uniform - POPULATION])
    require(all(a <= b for a, b in zip(run["curve"], run["curve"][1:])),
            f"{label} leader score decreased")
    require(population[0] == int(np.argmax(scores)), f"{label} final winner")
    require(run["tests"] == archive["tests"], f"{label} summary tests mismatch")
    ancestry = []
    current = population[0]
    while current != -1:
        ancestry.append(current)
        current = evolved[current]["parent"]
    ancestry.reverse()
    require(ancestry[0] < POPULATION, f"{label} missing founder")
    pairs = [(run["initial"], evolved[int(np.argmax(scores[:POPULATION]))]),
             (run["champion"], evolved[population[0]]), (run["random"], control)]
    pairs.extend(zip(run["lineage"], (evolved[i] for i in ancestry), strict=True))
    for summary, candidate in pairs:
        require(all(summary[key] == candidate[key] for key in ("id", "birth", "score", "metrics")),
                f"{label} summary individual mismatch")
        require(summary["traits"] == module.phenotype(np.asarray(candidate["genes"])),
                f"{label} phenotype mismatch")
    audit = {
        "seed": seed, "archive_sha256": sha256(raw).hexdigest(),
        "evolved_winner_id": population[0], "uniform_winner_id": best_uniform,
        "evolved_score": scores[population[0]], "uniform_score": baseline_scores[best_uniform],
        "lineage_ids": ancestry,
        **sampled_checks(module, archive, ancestry, control, label),
    }
    keys = {"task": task, "seed": seed, "featured_run": seed == featured}
    return audit, comparison(run, keys), list(ancestors(run, archive, keys))


def verify_task(task):
    raw = (RESULTS / task / "summary.json").read_bytes()
    summary = json.loads(raw)
    require(summary["task"] == task and [r["seed"] for r in summary["runs"]] == list(SEEDS),
            f"{task} missing or unordered seeds")
    required = {"code/evolve.py", f"code/{task}.py", "protocols/series.md", f"protocols/{task}.md"}
    require(required.issubset(summary["hashes"]), f"{task} source manifest incomplete")
    for filename, digest in summary["hashes"].items():
        source = (ROOT / filename).resolve()
        require(source.is_relative_to(ROOT) and sha256(source.read_bytes()).hexdigest() == digest,
                f"{task} protocol or source changed at {filename}")
    module = import_module(task)
    require(Path(module.__file__).resolve() == ROOT / "code" / f"{task}.py", f"{task} import location")
    featured = summary["featured_seed"]
    audits, comparisons, lineages = [], [], []
    for run in summary["runs"]:
        audit, comparison_row, chain = verify_run(module, task, run, featured)
        audits.append(audit)
        comparisons.append(comparison_row)
        lineages.extend(chain)
    representative = sorted(audits, key=lambda r: (r["evolved_score"], r["seed"]))[len(audits) // 2]
    require(representative["seed"] == featured, f"{task} median seed mismatch")
    result = {
        "summary_sha256": sha256(raw).hexdigest(), "verified_sources": summary["hashes"],
        "training_budget_per_method_per_seed": POPULATION + EXTRA,
        "shared_founders_per_seed": POPULATION,
        "genomes_reconstructed": len(audits) * (POPULATION + 2 * EXTRA),
        "population_rankings": len(audits) * (GENERATIONS + 1),
        "training_cases_checked": sum(a["training_cases_checked"] for a in audits),
        "shifted_cases_checked": sum(a["shifted_cases_checked"] for a in audits),
        "simulation_calls": sum(a["simulation_calls"] for a in audits),
        "median_seed": featured, "runs": audits,
    }
    print(f"{task} passed for {len(audits)} seeds, {result['simulation_calls']} simulation calls", flush=True)
    return result, comparisons, lineages


def trait_column(label):
    text = label.lower().replace("%", "pct").replace("/", " per ")
    return "trait_" + re.sub("[^a-z0-9]+", "_", text).strip("_")


def ancestors(run, ledger, keys):
    """Keep each birth once, even if the individual survives multiple generations."""
    generations = ledger["generations"]
    births = ledger["evolved"]
    previous = -1
    for depth, ancestor in enumerate(run["lineage"]):
        index = ancestor["id"]
        row = births[index]
        if row["parent"] != previous or ancestor["birth"] != row["birth"]:
            raise ValueError(f"Broken parent link for {keys}, ID {index}")
        first = row["birth"]
        present = [g["generation"] for g in generations[first:] if index in g["population"]]
        if not present or present[0] != first:
            raise ValueError(f"Missing individual at birth for {keys}, ID {index}")
        yield {
            **keys,
            "lineage_step": depth,
            "individual_id": index,
            "parent_id": previous,
            "birth_generation": first,
            "last_generation_present": present[-1],
            "rank_at_birth": generations[first]["population"].index(index) + 1,
            "final_champion": index == generations[-1]["best"],
            "training_score": row["score"],
            "score_change_from_parent": row["score"] - births[previous]["score"] if depth else None,
            "population_best_at_birth": generations[first]["best_score"],
            **row["metrics"],
            **{trait_column(label): value for label, value in ancestor["traits"].items()},
            **{f"gene_{i}": value for i, value in enumerate(row["genes"])},
        }
        previous = index
    if previous != generations[-1]["best"]:
        raise ValueError(f"Incomplete lineage for {keys}")


def comparison(run, keys):
    outcome = OUTCOMES[keys["task"]]
    champion = run["champion"]
    row = {
        **keys,
        "lineage_births": len(run["lineage"]),
        "first_population_success_generation": run["first_success"],
        "final_population_successes": run["population_successes"][-1],
        "outcome_name": outcome,
        "evolved_minus_initial": champion["score"] - run["initial"]["score"],
        "evolved_minus_uniform": champion["score"] - run["random"]["score"],
    }
    for label, candidate in (("founder", run["lineage"][0]), ("initial", run["initial"]),
                             ("evolved", champion), ("uniform", run["random"])):
        row[f"{label}_id"] = candidate["id"]
        row[f"{label}_birth"] = candidate["birth"]
        row[f"{label}_score"] = candidate["score"]
        row[f"{label}_success"] = candidate["metrics"]["success"]
        row[f"{label}_outcome"] = candidate["metrics"][outcome]
    for method in ("evolved", "uniform"):
        tests = run["tests"][method]
        if [test["case"] for test in tests] != [1, 2]:
            raise ValueError(f"Incomplete tests for {keys}, {method}")
        for test in tests:
            prefix = f"{method}_test_{test['case']}"
            row[f"{prefix}_score"] = test["score"]
            row[f"{prefix}_success"] = test["metrics"]["success"]
            row[f"{prefix}_outcome"] = test["metrics"][outcome]
    return row


def publish(name, data):
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=RESULTS, delete=False) as stream:
        temporary = Path(stream.name)
        if name.endswith(".csv"):
            columns = dict.fromkeys(key for row in data for key in row)
            writer = csv.DictWriter(stream, fieldnames=list(columns))
            writer.writeheader()
            writer.writerows(data)
        else:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    temporary.replace(RESULTS / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="Task names. Default verifies all four.")
    args = parser.parse_args()
    tasks = args.tasks or list(TASKS)
    if not set(tasks).issubset(TASKS) or len(set(tasks)) != len(tasks):
        parser.error(f"Choose distinct task names from {', '.join(TASKS)}")
    checks, runs, lineages = {}, [], []
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        for task, (audit, rows, chain) in zip(tasks, pool.map(verify_task, tasks), strict=True):
            checks[task] = audit
            runs.extend(rows)
            lineages.extend(chain)
    result = {
        "status": "passed", "tasks": checks, "absolute_tolerance": TOLERANCE,
        "scope": ("All genomes, selection and ancestry reconstructed from seeds and stored scores. "
                  "Sampled training cases and all shifted tests replayed with and without recording "
                  "using the original PyBullet simulators."),
        "training_cases_checked": sum(c["training_cases_checked"] for c in checks.values()),
        "shifted_cases_checked": sum(c["shifted_cases_checked"] for c in checks.values()),
        "simulation_calls": sum(c["simulation_calls"] for c in checks.values()),
    }
    publish("lineages.csv", lineages)
    publish("runs.csv", runs)
    publish("verification.json", result)
    print(f"Verified {len(runs)} runs, {len(lineages)} ancestry rows, "
          f"{result['simulation_calls']} simulation calls", flush=True)


if __name__ == "__main__":
    main()
