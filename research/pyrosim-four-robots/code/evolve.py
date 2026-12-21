"""Four ways to move. Evolve four kinds of robot in parallel and keep every birth."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import median
import argparse
import gzip
import importlib
import json
import math
import os
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ('burrower', 'acrobat', 'scavenger', 'amphibian')
SEEDS = (101, 211, 307, 419, 523)
POPULATION = 48
ELITES = 4
GENERATIONS = 60
NEW = POPULATION - ELITES


def normalize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unexpected type {type(value)}')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, default=normalize, allow_nan=False, separators=(',', ':')).encode()
    if path.suffix == '.gz':
        encoded = gzip.compress(encoded, compresslevel=4, mtime=0)
    temp = path.with_suffix('.part')
    temp.write_bytes(encoded)
    temp.replace(path)


def read(path):
    data = path.read_bytes()
    if path.suffix == '.gz':
        data = gzip.decompress(data)
    return json.loads(data)


def rank(rows):
    return sorted(rows, key=lambda row: (-row['score'], row['id']))


def test(module, genes, case=0):
    score, metrics, _ = module.simulate(genes, case=case, record=False)
    if not math.isfinite(score) or 'success' not in metrics:
        raise ValueError('Simulator returned incomplete outcome')
    return {'case': case, 'score': float(score), 'metrics': metrics}


def mutate(rng, parent, generation):
    spread = 0.17 + (0.035 - 0.17) * (generation - 1) / (GENERATIONS - 1)
    child = parent.copy()
    dim = len(parent)
    mask = rng.random(dim) < min(1., max(.18, 2 / dim))
    if not mask.any():
        mask[rng.integers(dim)] = True
    count = int(mask.sum())
    trial = parent[mask] + rng.normal(0, spread, count)
    bounded = 1 - np.abs(1 - trial % 2)
    reset = rng.random(count) < .08
    bounded[reset] = rng.random(reset.sum())
    child[mask] = bounded
    return child


def generation_log(g, population):
    return {'generation': g, 'population': [row['id'] for row in population],
            'best': population[0]['id'], 'best_score': population[0]['score'],
            'median': median(row['score'] for row in population),
            'completions': sum(int(row['metrics']['success']) for row in population)}


def evolve(module, seed):
    rng = np.random.default_rng(seed)
    founders = rng.random((POPULATION, module.DIM))
    rows = [{'id': i, 'parent': -1, 'birth': 0, 'genes': genes, **test(module, genes)}
            for i, genes in enumerate(founders)]
    population = rank(rows)
    history = [generation_log(0, population)]
    for generation in range(1, GENERATIONS + 1):
        next_population = population[:ELITES]
        for _ in range(NEW):
            parent = population[min(rng.choice(POPULATION, 3, replace=False))]
            genes = mutate(rng, parent['genes'], generation)
            child = {'id': len(rows), 'parent': parent['id'], 'birth': generation,
                     'genes': genes, **test(module, genes)}
            next_population.append(child)
            rows.append(child)
        population = rank(next_population)
        history.append(generation_log(generation, population))
    return rows, history


def lineage(evolved, index):
    chain = []
    while index >= 0:
        current = evolved[index]
        chain.append(current)
        index = current['parent']
    return chain[::-1]


def summary_row(module, row):
    return {k: row[k] for k in ('id', 'birth', 'score', 'metrics')} | {
        'traits': module.phenotype(np.asarray(row['genes']))}


def run_seed(module, seed):
    evolved, history = evolve(module, seed)
    uniform_rng = np.random.default_rng(50_000 + seed)
    uniform = [{'id': i, 'birth': 1 + (i - POPULATION) // NEW, 'genes': genes, **test(module, genes)}
               for i, genes in enumerate(uniform_rng.random((GENERATIONS * NEW, module.DIM)), POPULATION)]
    best = evolved[history[-1]['best']]
    control = rank(evolved[:POPULATION] + uniform)[0]
    tests = {name: [test(module, row['genes'], case) for case in (1, 2)]
             for name, row in [('evolved', best), ('uniform', control)]}
    chain = lineage(evolved, best['id'])
    summary = {'seed': seed, 'initial': summary_row(module, evolved[history[0]['best']]),
               'champion': summary_row(module, best), 'random': summary_row(module, control),
               'lineage': [summary_row(module, row) for row in chain], 'tests': tests,
               'first_success': next((r['birth'] for r in evolved if r['metrics']['success']), None),
               'curve': [g['best_score'] for g in history],
               'population_median': [g['median'] for g in history],
               'population_successes': [g['completions'] for g in history]}
    ledger = {'task': module.__name__, 'seed': seed, 'evolved': evolved, 'uniform': uniform,
              'generations': history, 'tests': tests}
    return ledger, summary


def run_task(task):
    module = importlib.import_module(task)
    paths = [ROOT / 'code' / name for name in ('evolve.py', task + '.py')]
    paths.extend(ROOT / 'protocols' / name for name in ('series.md', task + '.md'))
    hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}
    out = ROOT / 'results' / task
    start = datetime.now(timezone.utc)
    print(f'{start.isoformat()}  {task}  worker {os.getpid()} starting', flush=True)
    runs = []
    for seed in SEEDS:
        ledger, summary = run_seed(module, seed)
        write(out / f'{seed}.json.gz', ledger)
        runs.append(summary)
        print(f"{task:11s} {seed}   initial {summary['initial']['score']:.4f}   "
              f"evolved {summary['champion']['score']:.4f}   random {summary['random']['score']:.4f}   "
              f"lineage {len(summary['lineage'])}", flush=True)
    featured = sorted(runs, key=lambda r: (r['champion']['score'], r['seed']))[len(runs) // 2]
    if not all(sha256(p.read_bytes()).hexdigest() == hashes[str(p.relative_to(ROOT))] for p in paths):
        raise RuntimeError('Source changed during the run')
    finished = datetime.now(timezone.utc)
    result = {'task': task, 'start_utc': start.isoformat(), 'end_utc': finished.isoformat(),
              'worker': os.getpid(), 'hashes': hashes, 'featured_seed': featured['seed'], 'runs': runs}
    write(out / 'summary.json', result)
    return task, featured['seed'], (finished - start).total_seconds()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tasks', nargs='*', default=list(TASKS))
    args = cli.parse_args()
    if len(set(args.tasks)) != len(args.tasks) or not set(args.tasks).issubset(TASKS):
        cli.error('Supply each desired robot name once')
    with ProcessPoolExecutor(max_workers=len(args.tasks)) as pool:
        for task, seed, elapsed in pool.map(run_task, args.tasks):
            print(f'{task} complete, featured seed {seed}, elapsed {elapsed:.2f}s', flush=True)


if __name__ == '__main__':
    main()
