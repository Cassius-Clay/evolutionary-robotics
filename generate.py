import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyrosim.pyrosim as pyrosim

from motors import JOINT_NAMES


WORLD_FILE = Path(__file__).with_name("world.sdf")
BRAIN_FILE = Path(__file__).with_name("brain.nndf")
BODY_FILES = {"robot": "body.urdf", "hook": "hook.urdf", "quadruped": "quadruped.urdf"}
CUBE_SIZE = (1, 1, 1)
SENSOR_LINKS = ("Torso", "BackLeg", "FrontLeg")
LEGS = (("Front", 0, 1), ("Back", 0, -1), ("Left", -1, 0), ("Right", 1, 0))
FEET = tuple(f"{direction}Foot" for direction, _, _ in LEGS)


class ControllerLayout(NamedTuple):
    sensors: tuple[str, ...]
    joints: tuple[str, ...]
    motor_range: float

    @property
    def weight_shape(self):
        return len(self.sensors), len(self.joints)


LAYOUTS = {
    "robot": ControllerLayout(SENSOR_LINKS, JOINT_NAMES, 1.0),
    "quadruped": ControllerLayout(
        ("Torso", *(f"{direction}Leg" for direction, _, _ in LEGS), *FEET),
        tuple(joint for direction, _, _ in LEGS for joint in (f"Torso_{direction}Leg", f"{direction}Leg_{direction}Foot")),
        0.2,
    ),
}
WEIGHT_SHAPE = LAYOUTS["robot"].weight_shape
WIRINGS = {
    "one": ((1, 3, 1.0),),
    "two": ((1, 3, 1.0), (2, 3, 1.0)),
    "left": ((1, 3, -0.5), (1, 4, -0.5), (2, 4, -1.0)),
    "right": ((1, 3, 1.0), (2, 3, 0.5), (2, 4, 0.5)),
}


def body_path(body):
    return Path(__file__).with_name(BODY_FILES[body])


def brain_path(body):
    return BRAIN_FILE.with_name("quadruped.nndf") if body == "quadruped" else BRAIN_FILE


def Create_World(filename=WORLD_FILE):
    pyrosim.Start_SDF(str(filename))
    pyrosim.Send_Cube(name="Box", pos=[0, 4, 0.5], size=CUBE_SIZE)
    pyrosim.End()


def Generate_Body(filename=None, *, body="robot", quadruped_reach=1.0):
    if body == "quadruped" and (not np.isfinite(quadruped_reach) or quadruped_reach <= 0):
        raise ValueError("Quadruped reach must be positive and finite.")
    pyrosim.Start_URDF(str(body_path(body) if filename is None else filename))
    if body == "quadruped":
        send_quadruped(quadruped_reach)
    else:
        send_two_legged_robot()
    pyrosim.End()


def send_two_legged_robot():
    pyrosim.Send_Cube(name="Torso", pos=[0, 0, 1.5], size=CUBE_SIZE)
    for side, leg in ((-1, "BackLeg"), (1, "FrontLeg")):
        # These hinges sit at the side faces of the torso, in the root frame.
        pyrosim.Send_Joint(
            name=f"Torso_{leg}", parent="Torso", child=leg,
            type="revolute", position=[side * 0.5, 0, 1.5],
        )
        pyrosim.Send_Cube(name=leg, pos=[side * 0.5, 0, 0], size=CUBE_SIZE)


def send_quadruped(reach=1.0):
    pyrosim.Send_Cube(name="Torso", pos=[0, 0, 1], size=CUBE_SIZE)
    for direction, x, y in LEGS:
        leg, foot = f"{direction}Leg", f"{direction}Foot"
        axis = (abs(y), abs(x), 0)
        pyrosim.Send_Joint(
            name=f"Torso_{leg}", parent="Torso", child=leg, type="revolute",
            position=[x * 0.5, y * 0.5, 1], axis=axis,
        )
        pyrosim.Send_Cube(name=leg, pos=[x * reach * 0.5, y * reach * 0.5, 0],
                         size=[reach if x else 0.2, reach if y else 0.2, 0.2])
        pyrosim.Send_Joint(
            name=f"{leg}_{foot}", parent=leg, child=foot, type="revolute",
            position=[x * reach, y * reach, 0], axis=axis,
        )
        pyrosim.Send_Cube(name=foot, pos=[0, 0, -0.5], size=[0.2, 0.2, 1])


def write_brain(filename, edges, *, body="robot"):
    layout = LAYOUTS[body]
    pyrosim.Start_NeuralNetwork(str(filename))
    for name, link in enumerate(layout.sensors):
        pyrosim.Send_Sensor_Neuron(name=name, linkName=link)
    for name, joint in enumerate(layout.joints, start=len(layout.sensors)):
        pyrosim.Send_Motor_Neuron(name=name, jointName=joint)
    for source, target, weight in edges:
        pyrosim.Send_Synapse(sourceNeuronName=source, targetNeuronName=target, weight=weight)
    pyrosim.End()


def write_dense_brain(filename, weights, *, body="robot"):
    sensors, motors = LAYOUTS[body].weight_shape
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (sensors, motors) or not np.isfinite(weights).all():
        raise ValueError(f"Expected a finite {sensors} × {motors} matrix of sensor-to-motor weights.")
    edges = [
        (sensor, sensors + motor, float(weights[sensor, motor]))
        for sensor in range(sensors)
        for motor in range(motors)
    ]
    write_brain(filename, edges, body=body)


def Generate_Brain(wiring, seed=None, *, body="robot"):
    filename = brain_path(body)
    if wiring in WIRINGS:
        write_brain(filename, WIRINGS[wiring], body=body)
        return
    shape = LAYOUTS[body].weight_shape
    if wiring == "ones":
        weights = np.ones(shape)
    else:
        lower_bound = 0.0 if wiring == "positive" else -1.0
        weights = np.random.default_rng(seed).uniform(lower_bound, 1.0, shape)
    write_dense_brain(filename, weights, body=body)


def Create_Hook():
    # Each pair gives a hinge offset in the parent frame and a cube centre in
    # the new hinge frame. The root frame starts at the world origin.
    segments = (
        ((0, 0, 1), (0, 0, 0.5)),
        ((0, 0, 1), (0, 0, 0.5)),
        ((0, 0.5, 0.5), (0, 0.5, 0)),
        ((0, 1, 0), (0, 0.5, 0)),
        ((0, 0.5, -0.5), (0, 0, -0.5)),
        ((0, 0, -1), (0, 0, -0.5)),
    )
    pyrosim.Start_URDF(str(body_path("hook")))
    pyrosim.Send_Cube(name="Link0", pos=[0, 0, 0.5], size=CUBE_SIZE)
    for index, (hinge_offset, cube_offset) in enumerate(segments, start=1):
        parent = f"Link{index - 1}"
        child = f"Link{index}"
        pyrosim.Send_Joint(
            name=f"{parent}_{child}", parent=parent, child=child,
            type="revolute", position=hinge_offset,
        )
        pyrosim.Send_Cube(name=child, pos=cube_offset, size=CUBE_SIZE)
    pyrosim.End()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a world, a jointed body, and its neural network.")
    parser.add_argument("--body", choices=BODY_FILES, default="robot")
    parser.add_argument("--wiring", choices=("ones", "positive", "random", *WIRINGS), default="random")
    parser.add_argument("--seed", type=int, help="seed used for randomized weights")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if args.body == "quadruped" and args.wiring in WIRINGS:
        parser.error("The hand-wired presets use the two-legged robot's layout.")
    Create_World()
    if args.body == "hook":
        Create_Hook()
    else:
        Generate_Body(body=args.body)
        Generate_Brain(args.wiring, args.seed, body=args.body)
