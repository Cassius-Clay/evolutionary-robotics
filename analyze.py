import argparse
from pathlib import Path

import matplotlib
import numpy as np

from sensors import DATA_DIRECTORY, load_touch


def plot_touch(ax, traces):
    steps = np.arange(1, len(traces[0]) + 1)
    ax.step(steps, traces[0], where="post", label="Back leg", linewidth=2.8, color="#21618c")
    ax.step(steps, traces[1], where="post", label="Front leg", linewidth=1.25, color="#c45121")
    ax.set_yticks([-1, 1], ["−1  No contact", "+1  Contact"])
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlabel("Physics step")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")


def main():
    parser = argparse.ArgumentParser(description="Plot the two leg touch sensors.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIRECTORY)
    parser.add_argument("--output", type=Path, help="save the plot to a file instead of opening a window")
    args = parser.parse_args()

    if args.output:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        traces = load_touch(args.data_dir)
    except FileNotFoundError:
        parser.error(f"No sensor recordings in {args.data_dir}. Run simulate.py first.")
    if traces[0].shape != traces[1].shape or len(traces[0]) == 0:
        parser.error("Expected two nonempty sensor traces from the same run.")

    figure, ax = plt.subplots(figsize=(8, 2.9), layout="constrained")
    plot_touch(ax, traces)
    if args.output:
        figure.savefig(args.output, dpi=180)
    else:
        plt.show()


if __name__ == "__main__":
    main()
