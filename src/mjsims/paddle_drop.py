"""Drop the ball on a fixed paddle and see how long it stays on."""

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np

SCENE = Path(__file__).with_name("paddle.xml")


def load(tilt_degrees):
    """Load the scene and tilt the paddle. Positive tilt lowers the +x side."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    half = math.radians(tilt_degrees) / 2
    model.body("paddle").quat[:] = [math.cos(half), 0, math.sin(half), 0]  # rotation about y
    return model


def place_ball(model, data, height, offset):
    """Put the ball `height` above the paddle centre, shifted sideways by `offset`."""
    data.qpos[:3] = model.body("paddle").pos + [offset, 0, height + model.geom("ball").size[0]]


def touching(model, data, geom_name):
    """True if anything (here, only the ball can) is touching this geom."""
    geom_id = model.geom(geom_name).id
    return any(geom_id in contact.geom for contact in data.contact)


def simulate(model, data, seconds, on_step=lambda: None):
    """Step until time runs out or the ball hits the floor. Return its path and each paddle hit."""
    path, hits, was_touching = [data.qpos[:3].copy()], [], False
    while data.time < seconds:
        mujoco.mj_step(model, data)
        path.append(data.qpos[:3].copy())
        on_step()
        is_touching = touching(model, data, "face") or touching(model, data, "handle")
        if is_touching and not was_touching:
            hits.append((data.time, data.qpos[0]))
        was_touching = is_touching
        if touching(model, data, "floor"):
            return np.array(path), hits, True
    return np.array(path), hits, False


def watch(model, data, seconds, speed):
    """Run the same simulation in a window, slowed to `speed` times real time."""
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = model.body("paddle").pos
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.2, 90, -15
        start, next_frame = time.time(), 0.0

        def on_step():
            nonlocal next_frame
            if data.time >= next_frame:
                viewer.sync()
                next_frame += speed / 60
                time.sleep(max(0, start + data.time / speed - time.time()))

        result = simulate(model, data, seconds, on_step)
        time.sleep(1)
    return result


def plot(model, path, tilt_degrees, out):
    """Side view: the ball's path and the paddle's hitting surface."""
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.plot(path[:, 0] * 100, path[:, 2] * 100, color="#2a78d6", lw=2, label="path of ball centre")
    radius, angle = model.geom("face").size[0], math.radians(tilt_degrees)
    edge = np.array([-radius, radius]) * 100
    ax.plot(edge * math.cos(angle), model.body("paddle").pos[2] * 100 - edge * math.sin(angle),
            color="#52514e", lw=5, label="paddle face")
    ax.set(title=f"Side view, paddle tilted {tilt_degrees:g}°", xlabel="sideways (cm)", ylabel="height (cm)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(color="#e1e0d9", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tilt", type=float, default=0.0, help="paddle tilt in degrees")
    parser.add_argument("--height", type=float, default=0.3, help="drop height above the paddle (m)")
    parser.add_argument("--offset", type=float, default=0.0, help="start this far off centre (m)")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--view", action="store_true", help="watch it in a window")
    parser.add_argument("--speed", type=float, default=0.5, help="playback speed for --view")
    parser.add_argument("--out", type=Path, default=Path("out/paddle_drop.png"))
    args = parser.parse_args()

    model = load(args.tilt)
    data = mujoco.MjData(model)
    place_ball(model, data, args.height, args.offset)

    if args.view:
        path, hits, fell = watch(model, data, args.seconds, args.speed)
    else:
        path, hits, fell = simulate(model, data, args.seconds)

    for n, (when, x) in enumerate(hits[:8], 1):
        print(f"hit {n}: {when:.2f} s, {x * 100:+.1f} cm from centre")
    if len(hits) > 8:
        print(f"... {len(hits)} hits in total")
    print(f"fell off, reached the floor at {data.time:.2f} s" if fell else f"still on the paddle after {data.time:.1f} s")

    plot(model, path, args.tilt, args.out)
    print(f"plot: {args.out}")


if __name__ == "__main__":
    main()
