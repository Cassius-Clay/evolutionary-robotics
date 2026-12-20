"""Compare a frozen feedback controller with a tape of its nominal motor commands."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pybullet as p

from constants import STEPS
from evaluation import create_assets
from generate import LAYOUTS, write_dense_brain
from motors import TORQUE_LIMIT
from research.bullet_studies import BODY, MOTOR_RANGE, RHYTHM_CYCLES
from research.timestep_audit import read_results
from simulation import Simulation


CASES = {"nominal": (.5, False), "slippery": (.2, False), "grippy": (.9, False), "right_leg_failure": (.5, True)}
FAILURE_STEP = 450


def replay(assets, brain, friction, failure, commands=None):
    c = p.connect(p.DIRECT)
    try:
        world, model = assets
        sim = Simulation(c, BODY, brain_file=brain, world_file=world, robot_file=model,
                         motor_range=MOTOR_RANGE, cpg_cycles=RHYTHM_CYCLES)
        p.changeDynamics(sim.world.floor, -1, lateralFriction=friction, physicsClientId=c)
        start_x = sim.robot.position()[0]
        forces = (TORQUE_LIMIT,) * len(LAYOUTS[BODY].joints)
        impaired = tuple(0 if "RightLeg" in name else TORQUE_LIMIT for name in LAYOUTS[BODY].joints)
        tape = []
        for step in range(STEPS):
            # A neural command is logged after physics and takes effect on the next step.
            targets = commands[step - 1] if commands is not None and step else None
            command_step = step if targets is None else step - 1
            sample = sim.step(targets, impaired if failure and command_step >= FAILURE_STEP else forces)
            tape.append(sample.targets)
        return sample.position[0] - start_x, tape
    finally:
        p.disconnect(c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("research/evidence/genetic.json.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/research/feedback.json"))
    args = parser.parse_args()
    source = read_results(args.input)
    results = {}
    with TemporaryDirectory(prefix="ludobots-feedback-") as folder:
        location = Path(folder)
        assets = create_assets(location, BODY)
        brain = location / "controller.nndf"
        for seed, methods in source["runs"].items():
            pair = {}
            for name, trial in methods.items():
                expected = trial["best"]["fitness"]
                write_dense_brain(brain, trial["best"]["weights"], body=BODY)
                nominal, tape = replay(assets, brain, *CASES["nominal"])
                nominal_tape, _ = replay(assets, brain, *CASES["nominal"], commands=tape)
                if max(abs(nominal - expected), abs(nominal - nominal_tape)) > 2e-7:
                    raise RuntimeError(f"Nominal replay mismatch at seed {seed}, {name}.")
                effects = {"nominal": {"feedback": nominal, "command_tape": nominal_tape}}
                for case, setting in CASES.items():
                    if case == "nominal":
                        continue
                    live, _ = replay(assets, brain, *setting)
                    taped, _ = replay(assets, brain, *setting, commands=tape)
                    effects[case] = {"feedback": live, "command_tape": taped}
                pair[name] = effects
            results[seed] = pair
            print(seed, "verified nominal command tapes and tested three perturbations", flush=True)
    report = {"body": BODY, "case_columns": ["floor_friction", "right_leg_failure"], "cases": CASES,
              "fault_step": FAILURE_STEP, "physics_steps": STEPS, "runs": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
