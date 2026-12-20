import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pybullet as p

from constants import STEPS
from generate import LAYOUTS, Create_World, Generate_Body, write_dense_brain
from motors import TORQUE_LIMIT
from simulation import Simulation


def create_assets(directory, body="robot", *, quadruped_reach=1.0):
    world, model = directory / "world.sdf", directory / "body.urdf"
    Create_World(world)
    Generate_Body(model, body=body, quadruped_reach=quadruped_reach)
    return world, model


def evaluate(weights, *, assets, body="robot", motor_range=None, cpg_cycles=0.0, floor_friction=None,
             start_yaw=0.0, disabled_leg=None, disable_after=500, sensor_delay=0):
    with TemporaryDirectory(prefix="ludobots-brain-") as directory:
        brain = Path(directory) / "brain.nndf"
        write_dense_brain(brain, weights, body=body)
        client = p.connect(p.DIRECT)
        if client < 0:
            raise RuntimeError("Could not connect to PyBullet in headless mode.")
        try:
            world, model = assets
            simulation = Simulation(client, body, brain_file=brain, world_file=world, robot_file=model,
                                    motor_range=motor_range, cpg_cycles=cpg_cycles, sensor_delay=sensor_delay)
            if floor_friction is not None:
                p.changeDynamics(simulation.world.floor, -1, lateralFriction=floor_friction, physicsClientId=client)
            start_x = simulation.robot.position()[0]
            if start_yaw:
                p.resetBasePositionAndOrientation(simulation.robot.body_id, simulation.robot.position(),
                                                  p.getQuaternionFromEuler((0, 0, start_yaw)), physicsClientId=client)
            forces = (TORQUE_LIMIT,) * len(LAYOUTS[body].joints)
            damaged_forces = forces
            if disabled_leg is not None:
                damaged_forces = tuple(0.0 if f"{disabled_leg}Leg" in joint else TORQUE_LIMIT
                                       for joint in LAYOUTS[body].joints)
                if damaged_forces == forces or not 0 <= disable_after < STEPS:
                    raise ValueError("Specify an existing leg and a fault step within the rollout.")
            for step in range(STEPS):
                last = simulation.step(None, forces if step < disable_after else damaged_forces)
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
