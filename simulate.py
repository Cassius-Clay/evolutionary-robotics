import argparse
from math import isfinite
from pathlib import Path
import time

import numpy as np
import pybullet as p
import pybullet_data

from generate import BODY_FILES, WORLD_FILE, body_path
from motors import MOTIONS, TORQUE_LIMIT, command_motors, motor_joint_indices, save_motor_data, target_angles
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
    parser = argparse.ArgumentParser(description="Drive both leg joints and record the robot's response.")
    parser.add_argument("--body", choices=BODY_FILES, default="robot")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIRECTORY)
    parser.add_argument("--motion", choices=MOTIONS, default="gait")
    parser.add_argument("--max-torque", type=float, default=TORQUE_LIMIT, help="motor torque limit in N·m")
    parser.add_argument("--seed", type=int, default=0, help="random motion seed")
    args = parser.parse_args()

    if not WORLD_FILE.is_file() or not body_path(args.body).is_file():
        parser.error(f"Run python3 generate.py --body {args.body} first.")
    if not isfinite(args.max_torque) or args.max_torque <= 0:
        parser.error("--max-torque must be positive and finite.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")

    client = p.connect(p.DIRECT if args.headless else p.GUI)
    if client < 0:
        parser.exit(1, "Could not connect to PyBullet.\n")

    samples = np.empty((STEPS, 2), dtype=np.int8)
    observed_angles = np.empty((STEPS, 2))
    torso_positions = np.empty((STEPS + 1, 3))
    targets = target_angles(args.motion, STEPS, args.seed)
    forces = (args.max_torque, 0.0 if args.motion == "hold" else args.max_torque)
    recorded_steps = 0
    try:
        _, _, robot = load_scene(client, args.body)
        touch_links = touch_sensor_indices(client, robot) if args.body == "robot" else ()
        motor_joints = motor_joint_indices(client, robot) if touch_links else ()
        torso_positions[0] = p.getBasePositionAndOrientation(robot, physicsClientId=client)[0]
        if not args.headless:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
            p.resetDebugVisualizerCamera(7, 32, -25, [0, 0.8, 1.0], physicsClientId=client)
        for step in range(1, STEPS + 1):
            if not p.isConnected(client):
                break
            if motor_joints:
                command_motors(client, robot, motor_joints, targets[step - 1], forces)
            p.stepSimulation(physicsClientId=client)
            if touch_links:
                back, front = (read_touch(client, robot, link) for link in touch_links)
                samples[recorded_steps] = (back, front)
                joint_states = p.getJointStates(robot, motor_joints, physicsClientId=client)
                observed_angles[recorded_steps] = [state[0] for state in joint_states]
                recorded_steps += 1
                torso_positions[recorded_steps] = p.getBasePositionAndOrientation(robot, physicsClientId=client)[0]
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
        save_motor_data(
            args.data_dir, targets[:recorded_steps], observed_angles[:recorded_steps],
            torso_positions[:recorded_steps + 1],
        )
        x_travel = torso_positions[recorded_steps, 0] - torso_positions[0, 0]
        print(f"Net x travel after {recorded_steps} steps: {x_travel:+.3f} m")


if __name__ == "__main__":
    main()
