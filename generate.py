import argparse
from pathlib import Path

import pyrosim.pyrosim as pyrosim


SCENE_FILES = {
    "embedded-block": "embedded-block.sdf",
    "block": "block.sdf",
    "pair": "pair.sdf",
    "tower": "tower.sdf",
    "grid": "boxes.sdf",
}
TOWER_LEVELS = 10
SIZE_RATIO = 0.9
TOWER_SPACING = 2.0


def scene_path(scene):
    return Path(__file__).with_name(SCENE_FILES[scene])


def add_towers(rows, columns):
    for row in range(rows):
        y = (row - (rows - 1) / 2) * TOWER_SPACING
        for column in range(columns):
            x = (column - (columns - 1) / 2) * TOWER_SPACING
            bottom_z = 0.0
            for level in range(TOWER_LEVELS):
                side = SIZE_RATIO ** level
                pyrosim.Send_Cube(
                    name=f"Tower_{row}_{column}_{level}",
                    pos=[x, y, bottom_z + side / 2],
                    size=[side, side, side],
                )
                bottom_z += side


def create_world(scene):
    pyrosim.Start_SDF(str(scene_path(scene)))
    if scene in ("embedded-block", "block"):
        length, width, height = 1, 2, 3
        z = 0.5 if scene == "embedded-block" else height / 2
        pyrosim.Send_Cube(name="Block", pos=[0, 0, z], size=[length, width, height])
    elif scene == "pair":
        pyrosim.Send_Cube(name="Box1", pos=[0, 0, 0.5], size=[1, 1, 1])
        pyrosim.Send_Cube(name="Box2", pos=[0.7, 0, 1.75], size=[1, 1, 1])
    elif scene == "tower":
        add_towers(rows=1, columns=1)
    else:
        add_towers(rows=5, columns=5)
    pyrosim.End()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a Ludobots SDF scene.")
    parser.add_argument("--scene", choices=SCENE_FILES, default="grid")
    create_world(parser.parse_args().scene)
