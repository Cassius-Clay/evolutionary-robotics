import argparse
from math import isfinite
from pathlib import Path

import pybullet as p

from constants import STEPS
from generate import BODY_FILES, WORLD_FILE, body_path
from motors import MOTIONS, TORQUE_LIMIT, target_angles
from sensors import DATA_DIRECTORY
from simulation import Simulation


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

    targets = target_angles(args.motion, STEPS, args.seed)
    forces = (args.max_torque, 0.0 if args.motion == "hold" else args.max_torque)
    client = p.connect(p.DIRECT if args.headless else p.GUI)
    if client < 0:
        parser.exit(1, "Could not connect to PyBullet.\n")
    try:
        Simulation(client, args.body).run(targets, forces, args.data_dir, args.headless)
    finally:
        if p.isConnected(client):
            p.disconnect(client)


if __name__ == "__main__":
    main()
