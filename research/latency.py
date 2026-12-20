"""Replay fixed quadruped controllers with delayed contact readings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pybullet as p

from evaluation import create_assets, evaluate
from research.bullet_studies import BODY, MOTOR_RANGE, RHYTHM_CYCLES
from research.timestep_audit import read_results


DELAYS = (0, 1, 4, 12, 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("research/evidence/genetic.json.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/research/latency.json"))
    args = parser.parse_args()
    experiments = read_results(args.input)
    results = {}
    with TemporaryDirectory(prefix="ludobots-latency-") as folder:
        assets = create_assets(Path(folder), BODY)
        client = p.connect(p.DIRECT)
        try:
            timestep = p.getPhysicsEngineParameters(physicsClientId=client)["fixedTimeStep"]
        finally:
            p.disconnect(client)
        for seed, methods in experiments["runs"].items():
            results[seed] = {}
            for method, trial in methods.items():
                weights = trial["best"]["weights"]
                replay = [evaluate(weights, assets=assets, body=BODY, motor_range=MOTOR_RANGE,
                                   cpg_cycles=RHYTHM_CYCLES, floor_friction=.5, sensor_delay=delay) for delay in DELAYS]
                if abs(replay[0] - trial["best"]["fitness"]) > 2e-7:
                    raise RuntimeError(f"The zero-delay replay changed for {seed}, {method}.")
                results[seed][method] = replay
                print(seed, method, " ".join(f"{x:+.3f}" for x in replay), flush=True)
    report = {"delay_steps": DELAYS, "physics_timestep_s": timestep, "floor_friction": .5,
              "cpg_cycles": RHYTHM_CYCLES, "motor_range": MOTOR_RANGE, "signed_x_by_seed_and_method_m": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
