import argparse
import time

import pybullet as p


STEPS = 1000
DISPLAY_DELAY = 1 / 60


def main():
    parser = argparse.ArgumentParser(description="Step an empty PyBullet world.")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    args = parser.parse_args()

    client = p.connect(p.DIRECT if args.headless else p.GUI)
    if client < 0:
        parser.exit(1, "Could not connect to PyBullet.\n")

    try:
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
