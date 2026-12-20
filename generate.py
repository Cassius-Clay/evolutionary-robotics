import argparse
from pathlib import Path

import pyrosim.pyrosim as pyrosim

from motors import JOINT_NAMES


WORLD_FILE = Path(__file__).with_name("world.sdf")
BRAIN_FILE = Path(__file__).with_name("brain.nndf")
BODY_FILES = {"robot": "body.urdf", "hook": "hook.urdf"}
CUBE_SIZE = (1, 1, 1)
SENSOR_LINKS = ("Torso", "BackLeg", "FrontLeg")
WIRINGS = {
    "one": ((1, 3, 1.0),),
    "two": ((1, 3, 1.0), (2, 3, 1.0)),
    "left": ((1, 3, -0.5), (1, 4, -0.5), (2, 4, -1.0)),
    "right": ((1, 3, 1.0), (2, 3, 0.5), (2, 4, 0.5)),
}


def body_path(body):
    return Path(__file__).with_name(BODY_FILES[body])


def Create_World():
    pyrosim.Start_SDF(str(WORLD_FILE))
    pyrosim.Send_Cube(name="Box", pos=[0, 4, 0.5], size=CUBE_SIZE)
    pyrosim.End()


def Generate_Body():
    pyrosim.Start_URDF(str(body_path("robot")))
    pyrosim.Send_Cube(name="Torso", pos=[0, 0, 1.5], size=CUBE_SIZE)
    for side, leg in ((-1, "BackLeg"), (1, "FrontLeg")):
        # These hinges sit at the side faces of the torso, in the root frame.
        pyrosim.Send_Joint(
            name=f"Torso_{leg}", parent="Torso", child=leg,
            type="revolute", position=[side * 0.5, 0, 1.5],
        )
        pyrosim.Send_Cube(name=leg, pos=[side * 0.5, 0, 0], size=CUBE_SIZE)
    pyrosim.End()


def Generate_Brain(wiring):
    pyrosim.Start_NeuralNetwork(str(BRAIN_FILE))
    for name, link in enumerate(SENSOR_LINKS):
        pyrosim.Send_Sensor_Neuron(name=name, linkName=link)
    for name, joint in enumerate(JOINT_NAMES, start=len(SENSOR_LINKS)):
        pyrosim.Send_Motor_Neuron(name=name, jointName=joint)
    for source, target, weight in WIRINGS[wiring]:
        pyrosim.Send_Synapse(sourceNeuronName=source, targetNeuronName=target, weight=weight)
    pyrosim.End()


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
    parser.add_argument("--wiring", choices=WIRINGS, default="left", help="synaptic weights for the robot")
    args = parser.parse_args()
    Create_World()
    if args.body == "robot":
        Generate_Body()
        Generate_Brain(args.wiring)
    else:
        Create_Hook()
