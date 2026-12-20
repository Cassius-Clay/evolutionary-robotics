import argparse
from pathlib import Path

import matplotlib
import numpy as np

from generate import FEET
from motors import ANGLE_FILE, TARGET_FILES
from sensors import DATA_DIRECTORY, TORSO_TOUCH_FILE, load_touch


def plot_touch(ax, traces, torso=None):
    steps = np.arange(1, len(traces[0]) + 1)
    ax.step(steps, traces[0], where="post", label="Back leg", linewidth=2.8, color="#21618c")
    ax.step(steps, traces[1], where="post", label="Front leg", linewidth=1.25, color="#c45121")
    if torso is not None:
        ax.step(steps, torso, where="post", label="Torso", linewidth=1.0, linestyle="--", color="#40566e")
    ax.set_yticks([-1, 1], ["−1  No contact", "+1  Contact"])
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlabel("Physics step")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")


def plot_motors(ax, targets, angles):
    steps = np.arange(1, len(angles) + 1)
    for column, (leg, color) in enumerate((("Back", "#21618c"), ("Front", "#c45121"))):
        ax.plot(steps, angles[:, column], label=f"{leg} actual", color=color, linewidth=1.75)
        ax.plot(steps, targets[column], label=f"{leg} target", color=color, linestyle="--", alpha=0.65)
    ax.set_ylabel("Joint angle (rad)")
    ax.set_xlabel("Physics step")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", ncol=2)


def plot_quadruped(figure, recording):
    input_ax, feet_ax, travel_ax = figure.subplots(3, 1, sharex=True)
    with np.load(recording, allow_pickle=False) as trace:
        links = list(trace["sensors"])
        contacts = trace["contacts"]
        torso = trace["torso_input"] if "torso_input" in trace else contacts[:, links.index("Torso")]
        feet = contacts[:, [links.index(name) for name in FEET]].T
        x = trace["positions"][:, 0]
    steps = np.arange(1, len(torso) + 1)
    input_ax.plot(steps, torso, color="#165680")
    input_ax.set_ylabel("Torso input")
    feet_ax.imshow(feet, aspect="auto", interpolation="nearest", cmap="Blues", vmin=-1, vmax=1,
                   extent=(0.5, len(torso) + 0.5, 3.5, -0.5))
    feet_ax.set_yticks(range(len(FEET)), [name.removesuffix("Foot") for name in FEET])
    feet_ax.set_ylabel("Foot contact")
    travel_ax.plot(np.arange(len(x)), x - x[0], color="#ad4b27")
    travel_ax.set(ylabel="Signed x (m)", xlabel="Physics step")


def main():
    parser = argparse.ArgumentParser(description="Plot leg contact and recorded motor angles.")
    parser.add_argument("--body", choices=("robot", "quadruped"), default="robot")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIRECTORY)
    parser.add_argument("--output", type=Path, help="save the plot to a file instead of opening a window")
    args = parser.parse_args()

    if args.output:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.body == "quadruped":
        recording = args.data_dir / "quadruped-traces.npz"
        if not recording.is_file():
            parser.error(f"No quadruped recording in {args.data_dir}. Run simulate.py --body quadruped first.")
        figure = plt.figure(figsize=(8.5, 5), layout="constrained")
        plot_quadruped(figure, recording)
    else:
        figure = plot_two_legged_robot(args.data_dir, plt, parser)
    if args.output:
        figure.savefig(args.output, dpi=180)
    else:
        plt.show()


def plot_two_legged_robot(data_dir, plt, parser):
    try:
        traces = load_touch(data_dir)
    except FileNotFoundError:
        parser.error(f"No sensor recordings in {data_dir}. Run simulate.py first.")
    if traces[0].shape != traces[1].shape or len(traces[0]) == 0:
        parser.error("Expected two nonempty sensor traces from the same run.")

    torso_path = data_dir / TORSO_TOUCH_FILE
    torso = np.load(torso_path, allow_pickle=False) if torso_path.is_file() else None
    if torso is not None and torso.shape != traces[0].shape:
        parser.error("Torso and leg readings must come from the same run.")

    angles_path = data_dir / ANGLE_FILE
    if angles_path.is_file():
        try:
            angles = np.load(angles_path, allow_pickle=False)
            targets = tuple(np.load(data_dir / name, allow_pickle=False) for name in TARGET_FILES)
        except FileNotFoundError:
            parser.error(f"Incomplete motor recordings in {args.data_dir}. Run simulate.py again.")
        if angles.shape != (len(traces[0]), 2) or any(target.shape != traces[0].shape for target in targets):
            parser.error("Motor angles and touch readings must come from the same run.")
        figure, (contact_ax, motor_ax) = plt.subplots(
            2, 1, sharex=True, figsize=(8.5, 5), layout="constrained",
            gridspec_kw={"height_ratios": [1, 2]},
        )
        plot_touch(contact_ax, traces, torso)
        contact_ax.set_xlabel("")
        plot_motors(motor_ax, targets, angles)
    else:
        figure, ax = plt.subplots(figsize=(8, 2.9), layout="constrained")
        plot_touch(ax, traces, torso)
    return figure


if __name__ == "__main__":
    main()
