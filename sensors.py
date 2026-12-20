from pathlib import Path

import numpy as np
import pybullet as p


DATA_DIRECTORY = Path(__file__).with_name("data")
TOUCH_FILES = {
    "BackLeg": "backLegSensorValues.npy",
    "FrontLeg": "frontLegSensorValues.npy",
}


def touch_sensor_indices(client, robot):
    link_indices = {}
    for index in range(p.getNumJoints(robot, physicsClientId=client)):
        link_name = p.getJointInfo(robot, index, physicsClientId=client)[12].decode()
        link_indices[link_name] = index
    return tuple(link_indices[name] for name in TOUCH_FILES)


def read_touch(client, robot, link):
    contacts = p.getContactPoints(bodyA=robot, linkIndexA=link, physicsClientId=client)
    return 1 if any(contact[8] <= 0 for contact in contacts) else -1


def save_touch(directory, samples):
    directory.mkdir(parents=True, exist_ok=True)
    for column, filename in enumerate(TOUCH_FILES.values()):
        np.save(directory / filename, samples[:, column], allow_pickle=False)


def load_touch(directory):
    return tuple(np.load(directory / filename, allow_pickle=False) for filename in TOUCH_FILES.values())
