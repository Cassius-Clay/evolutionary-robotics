from pathlib import Path

import pyrosim.pyrosim as pyrosim


WORLD_FILE = Path(__file__).with_name("box.sdf")


def create_world():
    pyrosim.Start_SDF(str(WORLD_FILE))
    pyrosim.Send_Cube(name="Box", pos=[0, 0, 0.5], size=[1, 1, 1])
    pyrosim.End()


if __name__ == "__main__":
    create_world()
