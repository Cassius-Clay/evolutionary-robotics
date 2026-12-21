# Four robots in PyBullet

Lumiere experiment 004 asks which solutions survive a change of simulator and which designs emerge from a fresh search. The four independent tasks use PyBullet 3.2.7 in DIRECT mode. Each protocol identifies the approximations that remain. This is a simulation comparison. No physical prototypes were measured.

## Reproduce a run

Use CPython 3.11 on Linux x86-64. From this directory, run the following commands.

```sh
python -m pip install --only-binary=:all: -r requirements.txt
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
python code/study.py burrower
```

The other task names are `acrobat`, `scavenger` and `amphibian`. GitHub Actions runs all four jobs concurrently. Each job begins with the frozen designs in `prior/frozen.json`, then runs 5 paired evolution and uniform searches, each with 48 shared founders and 2,640 additional designs per method. See `protocols/series.md` for the sampling plan and each named protocol for its mechanics.

The results directory contains the frozen-design trials, per-seed candidate ledgers, summary and recorded motion of the filmed lineage. Solutions are ranked by their own task score. Success is defined by each physical task. Scores should not be compared across tasks or interpreted as hardware performance.

