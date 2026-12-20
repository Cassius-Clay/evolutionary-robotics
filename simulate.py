import argparse
from pathlib import Path
import time

import numpy as np
import pybullet as p
import pybullet_data

from generate import BODY_FILES, WORLD_FILE, body_path
from sensors import DATA_DIRECTORY, read_touch, save_touch, touch_sensor_indices


STEPS = 1000
DISPLAY_DELAY = 1 / 60


def load_scene(client, body):
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, -9.8, physicsClientId=client)
    floor = p.loadURDF("plane.urdf", physicsClientId=client)
    world_objects = p.loadSDF(str(WORLD_FILE), physicsClientId=client)
    robot = p.loadURDF(str(body_path(body)), physicsClientId=client)
    joint_count = p.getNumJoints(robot, physicsClientId=client)
    # Release Bullet's default joint motors so an external pull can bend the hinges.
    p.setJointMotorControlArray(
        robot, list(range(joint_count)), p.VELOCITY_CONTROL,
        forces=[0.0] * joint_count, physicsClientId=client,
    )
    return floor, world_objects, robot


def main():
    parser = argparse.ArgumentParser(description="Record touch sensors on a passive articulated robot.")
    parser.add_argument("--body", choices=BODY_FILES, default="robot")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIRECTORY)
    args = parser.parse_args()

    if not WORLD_FILE.is_file() or not body_path(args.body).is_file():
        parser.error(f"Run python3 generate.py --body {args.body} first.")

    client = p.connect(p.DIRECT if args.headless else p.GUI)
    if client < 0:
        parser.exit(1, "Could not connect to PyBullet.\n")

    samples = np.empty((STEPS, 2), dtype=np.int8)
    recorded_steps = 0
    try:
        _, _, robot = load_scene(client, args.body)
        touch_links = touch_sensor_indices(client, robot) if args.body == "robot" else ()
        if not args.headless:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
            p.resetDebugVisualizerCamera(7, 32, -25, [0, 0.8, 1.0], physicsClientId=client)
        for step in range(1, STEPS + 1):
            if not p.isConnected(client):
                break
            p.stepSimulation(physicsClientId=client)
            if touch_links:
                back, front = (read_touch(client, robot, link) for link in touch_links)
                samples[recorded_steps] = (back, front)
                recorded_steps += 1
                print(f"{step:4d}  BackLeg {back:+d}  FrontLeg {front:+d}", flush=True)
            else:
                print(step, flush=True)
            if not args.headless:
                time.sleep(DISPLAY_DELAY)
    except KeyboardInterrupt:
        pass
    finally:
        if p.isConnected(client):
            p.disconnect(client)

    if recorded_steps:
        save_touch(args.data_dir, samples[:recorded_steps])


if __name__ == "__main__":
    main()
