import time
from collections import deque
from math import sin, tau
from typing import NamedTuple

import numpy as np
import pybullet as p

from constants import DISPLAY_DELAY, STEPS
from generate import FEET, WORLD_FILE
from motors import save_motor_data
from robot import Robot
from sensors import TORSO_TOUCH_FILE, TOUCH_FILES, save_touch
from world import World


class Observation(NamedTuple):
    contacts: dict[str, int]
    targets: tuple[float, ...]
    angles: tuple[float, ...]
    position: tuple[float, float, float]
    torso_input: float


class Simulation:
    def __init__(self, client, body, brain_file=None, probe_angle=None, *, world_file=WORLD_FILE,
                 robot_file=None, motor_range=None, cpg_cycles=0.0, sensor_delay=0):
        if sensor_delay < 0:
            raise ValueError("Sensor delay must be nonnegative.")
        self.client = client
        self.body = body
        self.world = World(client, world_file)
        self.robot = Robot(client, body, brain_file, robot_file)
        self.layout = self.robot.layout
        self.motor_range = self.layout.motor_range if motor_range is None and self.layout else motor_range
        self.probe_angle = probe_angle
        self.cpg_cycles = cpg_cycles
        self.step_index = 0
        self.contact_history = deque(maxlen=sensor_delay + 1) if sensor_delay else None

    def step(self, targets, forces):
        if self.layout and targets is not None:
            self.robot.act(targets, forces)
        p.stepSimulation(physicsClientId=self.client)
        if self.layout is None:
            return None

        contacts = self.robot.sense()
        torso_input = float(contacts["Torso"])
        if targets is None:
            inputs = contacts
            if self.contact_history is not None:
                if not self.contact_history:
                    self.contact_history.extend([contacts] * (self.contact_history.maxlen - 1))
                self.contact_history.append(contacts)
                inputs = self.contact_history[0]
                torso_input = float(inputs["Torso"])
            if self.cpg_cycles:
                phase = ((self.step_index / STEPS) * self.cpg_cycles) % 1.0
                torso_input = sin(tau * phase)
                inputs = {**inputs, "Torso": torso_input}
            targets = self.robot.think(inputs, self.probe_angle)
            if self.probe_angle is None:
                targets = tuple(target * self.motor_range for target in targets)
            self.robot.act(targets, forces)
        self.step_index += 1
        return Observation(contacts, tuple(targets), self.robot.angles(), self.robot.position(), torso_input)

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
                elif self.body == "quadruped":
                    records.append(observation)
                    feet = " ".join(f"{observation.contacts[name]:+d}" for name in FEET)
                    travelled = observation.position[0] - initial_position[0]
                    print(f"{index + 1:4d}  Feet {feet}  Signed x {travelled:+.3f} m", flush=True)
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

        if not records:
            return
        positions = np.array([initial_position, *(item.position for item in records)])
        targets = np.array([item.targets for item in records])
        angles = np.array([item.angles for item in records])
        if self.body == "quadruped":
            data_dir.mkdir(parents=True, exist_ok=True)
            sensors = self.layout.sensors
            np.savez_compressed(
                data_dir / "quadruped-traces.npz", sensors=sensors, joints=self.layout.joints,
                contacts=np.array([[item.contacts[name] for name in sensors] for item in records], dtype=np.int8),
                targets=targets, angles=angles, positions=positions,
                torso_input=np.array([item.torso_input for item in records]), cpg_cycles=self.cpg_cycles,
            )
        else:
            contacts = np.array([[item.contacts[name] for name in TOUCH_FILES] for item in records], dtype=np.int8)
            save_touch(data_dir, contacts)
            torso = np.array([item.contacts["Torso"] for item in records], dtype=np.int8)
            np.save(data_dir / TORSO_TOUCH_FILE, torso, allow_pickle=False)
            save_motor_data(data_dir, targets, angles, positions)
        x_travel = positions[-1, 0] - positions[0, 0]
        print(f"Net x travel after {len(records)} steps: {x_travel:+.3f} m")
