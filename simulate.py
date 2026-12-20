import argparse
from math import isfinite, pi
from pathlib import Path

import pybullet as p

from constants import STEPS
from generate import BODY_FILES, BRAIN_FILE, WORLD_FILE, body_path
from motors import MOTIONS, TORQUE_LIMIT, target_angles
from sensors import DATA_DIRECTORY
from simulation import Simulation


def main():
    parser = argparse.ArgumentParser(description="Record the robot's touch neurons and joint commands.")
    parser.add_argument("--body", choices=BODY_FILES, default="robot")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIRECTORY)
    parser.add_argument("--motion", choices=("neural", *MOTIONS), default="neural")
    parser.add_argument("--brain", type=Path, default=BRAIN_FILE, help="NNDF controller to replay")
    parser.add_argument("--probe", action="store_true", help="set both motor neurons to π/4 rad for the wiring check")
    parser.add_argument("--max-torque", type=float, default=TORQUE_LIMIT, help="motor torque limit in N·m")
    parser.add_argument("--seed", type=int, default=0, help="random motion seed")
    args = parser.parse_args()

    if not WORLD_FILE.is_file() or not body_path(args.body).is_file():
        parser.error(f"Run python3 generate.py --body {args.body} first.")
    if not isfinite(args.max_torque) or args.max_torque <= 0:
        parser.error("--max-torque must be positive and finite.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    neural_robot = args.body == "robot" and args.motion == "neural"
    if neural_robot and not args.brain.is_file():
        parser.error(f"Controller file {args.brain} is missing. Generate a brain or provide a saved controller.")
    if args.probe and not neural_robot:
        parser.error("--probe requires the robot in neural mode.")

    targets = None if args.motion == "neural" else target_angles(args.motion, STEPS, args.seed)
    forces = (args.max_torque, 0.0 if args.motion == "hold" else args.max_torque)
    client = p.connect(p.DIRECT if args.headless else p.GUI)
    if client < 0:
        parser.exit(1, "Could not connect to PyBullet.\n")
    try:
        simulation = Simulation(
            client, args.body, brain_file=args.brain if neural_robot else None,
            probe_angle=pi / 4 if args.probe else None,
        )
        simulation.run(targets, forces, args.data_dir, args.headless)
    finally:
        if p.isConnected(client):
            p.disconnect(client)


if __name__ == "__main__":
    main()
