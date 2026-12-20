import argparse
from pathlib import Path

import numpy as np
import pyrosim.pyrosim as pyrosim

from motors import JOINT_NAMES


WORLD_FILE = Path(__file__).with_name("world.sdf")
BRAIN_FILE = Path(__file__).with_name("brain.nndf")
BODY_FILES = {"robot": "body.urdf", "hook": "hook.urdf"}
CUBE_SIZE = (1, 1, 1)
SENSOR_LINKS = ("Torso", "BackLeg", "FrontLeg")
WEIGHT_SHAPE = (len(SENSOR_LINKS), len(JOINT_NAMES))
WIRINGS = {
    "one": ((1, 3, 1.0),),
    "two": ((1, 3, 1.0), (2, 3, 1.0)),
    "left": ((1, 3, -0.5), (1, 4, -0.5), (2, 4, -1.0)),
    "right": ((1, 3, 1.0), (2, 3, 0.5), (2, 4, 0.5)),
}


def body_path(body):
    return Path(__file__).with_name(BODY_FILES[body])


def Create_World(filename=WORLD_FILE):
    pyrosim.Start_SDF(str(filename))
    pyrosim.Send_Cube(name="Box", pos=[0, 4, 0.5], size=CUBE_SIZE)
    pyrosim.End()


def Generate_Body(filename=None):
    pyrosim.Start_URDF(str(body_path("robot") if filename is None else filename))
    pyrosim.Send_Cube(name="Torso", pos=[0, 0, 1.5], size=CUBE_SIZE)
    for side, leg in ((-1, "BackLeg"), (1, "FrontLeg")):
        # These hinges sit at the side faces of the torso, in the root frame.
        pyrosim.Send_Joint(
            name=f"Torso_{leg}", parent="Torso", child=leg,
            type="revolute", position=[side * 0.5, 0, 1.5],
        )
        pyrosim.Send_Cube(name=leg, pos=[side * 0.5, 0, 0], size=CUBE_SIZE)
    pyrosim.End()


def write_brain(filename, edges):
    pyrosim.Start_NeuralNetwork(str(filename))
    for name, link in enumerate(SENSOR_LINKS):
        pyrosim.Send_Sensor_Neuron(name=name, linkName=link)
    for name, joint in enumerate(JOINT_NAMES, start=len(SENSOR_LINKS)):
        pyrosim.Send_Motor_Neuron(name=name, jointName=joint)
    for source, target, weight in edges:
        pyrosim.Send_Synapse(sourceNeuronName=source, targetNeuronName=target, weight=weight)
    pyrosim.End()


def write_dense_brain(filename, weights):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != WEIGHT_SHAPE or not np.isfinite(weights).all():
        raise ValueError("Expected a finite 3 × 2 matrix of sensor-to-motor weights.")
    edges = [
        (sensor, len(SENSOR_LINKS) + motor, float(weights[sensor, motor]))
        for sensor in range(len(SENSOR_LINKS))
        for motor in range(len(JOINT_NAMES))
    ]
    write_brain(filename, edges)


def Generate_Brain(wiring, seed=None):
    if wiring in WIRINGS:
        write_brain(BRAIN_FILE, WIRINGS[wiring])
        return
    if wiring == "ones":
        weights = np.ones(WEIGHT_SHAPE)
    else:
        lower_bound = 0.0 if wiring == "positive" else -1.0
        weights = np.random.default_rng(seed).uniform(lower_bound, 1.0, WEIGHT_SHAPE)
    write_dense_brain(BRAIN_FILE, weights)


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
    Create_World()
    if args.body == "robot":
        Generate_Body()
        if args.seed is not None and args.seed < 0:
            parser.error("--seed must be nonnegative.")
        Generate_Brain(args.wiring, args.seed)
    else:
        Create_Hook()
