import argparse
from math import isfinite, pi
from pathlib import Path

import pybullet as p

from constants import STEPS
from generate import BODY_FILES, LAYOUTS, WORLD_FILE, body_path, brain_path
from motors import MOTIONS, TORQUE_LIMIT, target_angles
from sensors import DATA_DIRECTORY
from simulation import Simulation


def main():
    parser = argparse.ArgumentParser(description="Record the robot's touch neurons and joint commands.")
    parser.add_argument("--body", choices=BODY_FILES, default="robot")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIRECTORY)
    parser.add_argument("--motion", choices=("neural", *MOTIONS), default="neural")
    parser.add_argument("--brain", type=Path, help="NNDF controller to replay")
    parser.add_argument("--probe", action="store_true", help="command every joint to π/4 rad for the wiring check")
    parser.add_argument("--max-torque", type=float, default=TORQUE_LIMIT, help="motor torque limit in N·m")
    parser.add_argument("--motor-range", type=float, help="neural target range in radians, overriding the body's default")
    parser.add_argument("--cpg-cycles", type=float, default=0.0,
                        help="rhythm cycles per 1000 physics steps, or 0 for torso touch feedback")
    parser.add_argument("--seed", type=int, default=0, help="random motion seed")
    args = parser.parse_args()

    if not WORLD_FILE.is_file() or not body_path(args.body).is_file():
        parser.error(f"Run python3 generate.py --body {args.body} first.")
    if not isfinite(args.max_torque) or args.max_torque <= 0:
        parser.error("--max-torque must be positive and finite.")
    if args.motor_range is not None and (not isfinite(args.motor_range) or args.motor_range <= 0):
        parser.error("--motor-range must be positive and finite.")
    if not isfinite(args.cpg_cycles) or args.cpg_cycles < 0:
        parser.error("--cpg-cycles must be finite and nonnegative.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if args.body == "quadruped" and args.motion != "neural":
        parser.error("The manual motions use the two-joint robot. Use --body robot or a quadruped brain.")
    layout = LAYOUTS.get(args.body)
    neural_robot = layout is not None and args.motion == "neural"
    brain = (args.brain or brain_path(args.body)) if neural_robot else None
    if brain is not None and not brain.is_file():
        parser.error(f"Controller file {brain} is missing. Generate a brain or provide a saved controller.")
    if args.probe and not neural_robot:
        parser.error("--probe requires the robot in neural mode.")
    if args.cpg_cycles and (not neural_robot or args.probe):
        parser.error("The rhythm input requires unforced neural control.")

    targets = None if args.motion == "neural" else target_angles(args.motion, STEPS, args.seed)
    forces = (args.max_torque,) * len(layout.joints) if layout else ()
    if args.motion == "hold" and layout:
        forces = (args.max_torque, 0.0)
    client = p.connect(p.DIRECT if args.headless else p.GUI)
    if client < 0:
        parser.exit(1, "Could not connect to PyBullet.\n")
    try:
        simulation = Simulation(
            client, args.body, brain_file=brain, probe_angle=pi / 4 if args.probe else None,
            motor_range=args.motor_range, cpg_cycles=args.cpg_cycles,
        )
        simulation.run(targets, forces, args.data_dir, args.headless)
    finally:
        if p.isConnected(client):
            p.disconnect(client)


if __name__ == "__main__":
    main()
