"""Replay frozen graduate-track controllers at finer integrator steps."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from research.springs import DT, make_body, rollout


def read_results(path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text(encoding="utf-8"))


def audit(graduate_results, ratios):
    baseline_steps = graduate_results["steps"]
    checks = {}
    for shape, group in graduate_results["E_gradients"]["trained_bodies"].items():
        body = make_body(shape)
        checks[shape] = {}
        for seed, run in group["runs"].items():
            weights = run["winner"]["weights"]
            tests = []
            for ratio in ratios:
                timestep = DT / ratio
                _, dx, position, _, _ = rollout(body, weights, steps=baseline_steps * ratio, dt=timestep,
                                                frequency=graduate_results["rhythm_hz"],
                                                friction=graduate_results["training_friction"])
                speed = np.linalg.norm(np.diff(position, axis=0), axis=-1) / timestep
                tests.append({"dt": timestep, "x_m": dx, "min_y_m": float(position[..., 1].min()),
                              "max_y_m": float(position[..., 1].max()), "max_node_speed_m_s": float(speed.max())})
            checks[shape][seed] = tests
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("research/evidence/diff_projects.json.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/research/timestep_audit.json"))
    args = parser.parse_args()
    checks = audit(read_results(args.input), (1, 2, 4, 8))
    for shape, runs in checks.items():
        for seed, tests in runs.items():
            print(shape, seed, " ".join(f"{row['x_m']:+.3f} m" for row in tests))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
