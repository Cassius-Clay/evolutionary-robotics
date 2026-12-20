import time
from typing import NamedTuple

import numpy as np
import pybullet as p

from constants import DISPLAY_DELAY, STEPS
from generate import WORLD_FILE
from motors import save_motor_data
from robot import Robot
from sensors import TORSO_TOUCH_FILE, TOUCH_FILES, save_touch
from world import World


class Observation(NamedTuple):
    contacts: dict[str, int]
    targets: tuple[float, float]
    angles: tuple[float, float]
    position: tuple[float, float, float]


class Simulation:
    def __init__(self, client, body, brain_file=None, probe_angle=None, *, world_file=WORLD_FILE, robot_file=None):
        self.client = client
        self.world = World(client, world_file)
        self.robot = Robot(client, body, brain_file, robot_file)
        self.instrumented = body == "robot"
        self.probe_angle = probe_angle

    def step(self, targets, forces):
        if self.instrumented and targets is not None:
            self.robot.act(targets, forces)
        p.stepSimulation(physicsClientId=self.client)
        if not self.instrumented:
            return None

        contacts = self.robot.sense()
        if targets is None:
            targets = self.robot.think(contacts, self.probe_angle)
            self.robot.act(targets, forces)
        return Observation(contacts, tuple(targets), self.robot.angles(), self.robot.position())

    def run(self, targets, forces, data_dir, headless):
        if not headless:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
            p.resetDebugVisualizerCamera(7, 32, -25, [0, 0.8, 1.0], physicsClientId=self.client)

        initial_position = self.robot.position()
        records = []
        try:
            for index in range(STEPS):
                if not p.isConnected(self.client):
                    break
                observation = self.step(None if targets is None else targets[index], forces)
                if observation is None:
                    print(index + 1, flush=True)
                else:
                    records.append(observation)
                    torso = observation.contacts["Torso"]
                    back = observation.contacts["BackLeg"]
                    front = observation.contacts["FrontLeg"]
                    back_target, front_target = observation.targets
                    print(
                        f"{index + 1:4d}  Torso {torso:+d}  BackLeg {back:+d}  FrontLeg {front:+d}"
                        f"  Targets {back_target:+.3f}, {front_target:+.3f} rad",
                        flush=True,
                    )
                if not headless:
                    time.sleep(DISPLAY_DELAY)
        except KeyboardInterrupt:
            pass

        if records:
            contacts = np.array([[item.contacts[name] for name in TOUCH_FILES] for item in records], dtype=np.int8)
            positions = np.array([initial_position, *(item.position for item in records)])
            save_touch(data_dir, contacts)
            torso = np.array([item.contacts["Torso"] for item in records], dtype=np.int8)
            np.save(data_dir / TORSO_TOUCH_FILE, torso, allow_pickle=False)
            save_motor_data(
                data_dir, np.array([item.targets for item in records]),
                np.array([item.angles for item in records]), positions,
            )
            x_travel = positions[-1, 0] - positions[0, 0]
            print(f"Net x travel after {len(records)} steps: {x_travel:+.3f} m")
