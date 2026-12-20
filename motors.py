from math import pi

import numpy as np
import pybullet as p


TORQUE_LIMIT = 12.0
JOINT_NAMES = ("Torso_BackLeg", "Torso_FrontLeg")
TARGET_FILES = ("backLegTargetAngles.npy", "frontLegTargetAngles.npy")
ANGLE_FILE = "jointAngles.npy"
POSITION_FILE = "torsoPositions.npy"

# Each leg has its own amplitude, cycles per run, and phase offset.
WAVES = {
    "sway": ((pi / 4, 1, 0), (pi / 4, 1, 0)),
    "opposed": ((pi / 4, 1, 0), (pi / 4, 1, pi)),
    "in-phase": ((pi / 4, 5, 0), (pi / 4, 5, 0)),
    "gait": ((pi / 4, 5, 0), (pi / 4, 5, pi / 4)),
    "mixed-frequency": ((pi / 4, 1, 0), (pi / 4, 2, 0)),
}
MOTIONS = ("hold", "tiptoe", "random", *WAVES)


class JointMotor:
    def __init__(self, client, robot, index):
        self.client = client
        self.robot = robot
        self.index = index

    def angle(self):
        return p.getJointState(self.robot, self.index, physicsClientId=self.client)[0]


def motor_joint_indices(client, robot):
    joints_by_name = {}
    for index in range(p.getNumJoints(robot, physicsClientId=client)):
        joint_name = p.getJointInfo(robot, index, physicsClientId=client)[1].decode()
        joints_by_name[joint_name] = index
    return tuple(joints_by_name[name] for name in JOINT_NAMES)


def target_angles(motion, steps, seed=0):
    if motion == "hold":
        return np.zeros((steps, 2))
    if motion == "tiptoe":
        return np.tile((-pi / 4, pi / 4), (steps, 1))
    if motion == "random":
        return np.random.default_rng(seed).uniform(-pi / 2, pi / 2, (steps, 2))

    time_radians = np.linspace(0, 2 * pi, steps)
    return np.column_stack([
        amplitude * np.sin(cycles * time_radians + phase)
        for amplitude, cycles, phase in WAVES[motion]
    ])


def command_motors(client, robot, joints, targets, forces):
    p.setJointMotorControlArray(
        robot, joints, p.POSITION_CONTROL, targetPositions=list(targets),
        forces=forces, physicsClientId=client,
    )


def save_motor_data(directory, targets, angles, positions):
    for column, filename in enumerate(TARGET_FILES):
        np.save(directory / filename, targets[:, column], allow_pickle=False)
    np.save(directory / ANGLE_FILE, angles, allow_pickle=False)
    np.save(directory / POSITION_FILE, positions, allow_pickle=False)
