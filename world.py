import pybullet as p
import pybullet_data

from constants import GRAVITY
from generate import WORLD_FILE


class World:
    def __init__(self, client, filename=WORLD_FILE):
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        p.setGravity(*GRAVITY, physicsClientId=client)
        self.floor = p.loadURDF("plane.urdf", physicsClientId=client)
        self.scenery = p.loadSDF(str(filename), physicsClientId=client)
