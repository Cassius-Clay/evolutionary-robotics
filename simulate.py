import argparse
import time

import pybullet as p
import pybullet_data

from generate import SCENE_FILES, scene_path


STEPS = 1000
DISPLAY_DELAY = 1 / 60


def load_scene(client, scene):
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, -9.8, physicsClientId=client)
    floor = p.loadURDF("plane.urdf", physicsClientId=client)
    objects = p.loadSDF(str(scene_path(scene)), physicsClientId=client)
    return floor, objects


def main():
    parser = argparse.ArgumentParser(description="Simulate blocks and towers with gravity.")
    parser.add_argument("--scene", choices=SCENE_FILES, default="grid")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    args = parser.parse_args()

    if not scene_path(args.scene).is_file():
        parser.error(f"Run python3 generate.py --scene {args.scene} first.")

    client = p.connect(p.DIRECT if args.headless else p.GUI)
    if client < 0:
        parser.exit(1, "Could not connect to PyBullet.\n")

    try:
        load_scene(client, args.scene)
        if not args.headless:
            distance, target_z = {
                "grid": (19, 2.9),
                "tower": (12, 3.0),
            }.get(args.scene, (6, 1.4))
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
            p.resetDebugVisualizerCamera(distance, 48, -28, [0, 0, target_z], physicsClientId=client)
        for step in range(1, STEPS + 1):
            if not p.isConnected(client):
                break
            p.stepSimulation(physicsClientId=client)
            print(step, flush=True)
            if not args.headless:
                time.sleep(DISPLAY_DELAY)
    except KeyboardInterrupt:
        pass
    finally:
        if p.isConnected(client):
            p.disconnect(client)


if __name__ == "__main__":
    main()
