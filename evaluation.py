import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pybullet as p

from constants import STEPS
from generate import LAYOUTS, Create_World, Generate_Body, write_dense_brain
from motors import TORQUE_LIMIT
from simulation import Simulation


def create_assets(directory, body="robot"):
    world, model = directory / "world.sdf", directory / "body.urdf"
    Create_World(world)
    Generate_Body(model, body=body)
    return world, model


def evaluate(weights, *, assets, body="robot", motor_range=None, cpg_cycles=0.0):
    with TemporaryDirectory(prefix="ludobots-brain-") as directory:
        brain = Path(directory) / "brain.nndf"
        write_dense_brain(brain, weights, body=body)
        client = p.connect(p.DIRECT)
        if client < 0:
            raise RuntimeError("Could not connect to PyBullet in headless mode.")
        try:
            world, model = assets
            simulation = Simulation(client, body, brain_file=brain, world_file=world, robot_file=model,
                                    motor_range=motor_range, cpg_cycles=cpg_cycles)
            start_x = simulation.robot.position()[0]
            forces = (TORQUE_LIMIT,) * len(LAYOUTS[body].joints)
            for _ in range(STEPS):
                last = simulation.step(None, forces)
            return last.position[0] - start_x
        finally:
            p.disconnect(client)


def write_results(output_dir, report):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".run-") as directory:
        staging = Path(directory)
        for name in ("initial", "best"):
            if name in report:
                write_dense_brain(staging / f"{name}.nndf", report[name]["weights"], body=report.get("body", "robot"))
        (staging / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for path in sorted(staging.iterdir()):
            path.replace(output_dir / path.name)
