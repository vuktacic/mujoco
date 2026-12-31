"""Drop the ball, measure each rebound, plot height against time."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

SCENE = Path(__file__).with_name("ball.xml")
TARGET = 0.64  # rebound height / drop height


def simulate(model, seconds):
    """Return time and the height of the ball's lowest point (negative = sunk into the floor)."""
    data = mujoco.MjData(model)
    radius = model.geom("ball").size[0]
    times, heights = [data.time], [data.qpos[2] - radius]
    while data.time < seconds:
        mujoco.mj_step(model, data)
        times.append(data.time)
        heights.append(data.qpos[2] - radius)  # free joint qpos: x y z, then quaternion
    return np.array(times), np.array(heights)


def find_peaks(heights, min_height=0.02):
    """Indices of the top of each rebound, ignoring tiny ones."""
    mid = heights[1:-1]
    is_peak = (mid > heights[:-2]) & (mid >= heights[2:]) & (mid > min_height)
    return np.flatnonzero(is_peak) + 1


def plot(times, heights, peaks, path):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.plot(times, heights, color="#2a78d6", lw=2, label="ball")
    targets = heights[0] * TARGET ** np.arange(1, len(peaks) + 1)
    ax.scatter(times[peaks], targets, marker="_", s=500, color="#52514e", zorder=3,
               label=f"target peaks ({TARGET} per bounce)")
    ax.set(title="Ball height after a drop", xlabel="time (s)", ylabel="height above floor (m)")
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stiffness", type=float, help="override the value in ball.xml")
    parser.add_argument("--damping", type=float, help="override the value in ball.xml")
    parser.add_argument("--timestep", type=float, help="seconds, override the value in ball.xml")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--out", type=Path, default=Path("out/ball_drop.png"))
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    solref = model.geom("ball").solref
    if args.stiffness is not None:
        solref[0] = -args.stiffness
    if args.damping is not None:
        solref[1] = -args.damping
    if args.timestep is not None:
        model.opt.timestep = args.timestep

    times, heights = simulate(model, args.seconds)
    peaks = find_peaks(heights)

    print(f"stiffness {-solref[0]:g}  damping {-solref[1]:g}  timestep {model.opt.timestep * 1000:g} ms")
    print(f"deepest sink into floor: {-heights.min() * 1000:.1f} mm (ball radius 20 mm)")
    previous = heights[0]
    for n, height in enumerate(heights[peaks], 1):
        print(f"bounce {n}: {height:.3f} m  ratio {height / previous:.3f}  (target {TARGET})")
        previous = height

    plot(times, heights, peaks, args.out)
    print(f"plot: {args.out}")


if __name__ == "__main__":
    main()
