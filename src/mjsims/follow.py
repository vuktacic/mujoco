"""Steer the SO101's hand with the mouse and keyboard, and stack two blocks."""

import ctypes
import threading
import time
from pathlib import Path

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from mjsims.reach_score import JAWS_OPEN, draw_grasp_space, reach_score

SCENE = Path(__file__).parents[2] / "models/robotstudio_so101/scene.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
HOME = np.array([0.0, -0.3, 0.6, 0.6, 0.0])  # relaxed pose in radians, same order as JOINTS

GRIP_OPEN, GRIP_CLOSED = 0.6, -0.17  # radians. Closed aims past the block, so the jaws squeeze it.
BLOCKS = {"block1": ([0.22, 0.07], [0.2, 0.4, 1.0, 1.0]), "block2": ([0.22, -0.07], [0.7, 0.3, 0.9, 1.0])}
BLOCK_HALF = 0.015  # half a block's width in metres, so blocks are 3 cm cubes

MAX_JOINT_SPEED = 3.0  # rad/s. Lower = lazier arm.
TURN_SPEED = np.radians(60)  # rad/s while a WASD key is held
DAMPING = 0.02  # Higher = calmer near full stretch, but slower to close the last gap.
TIP_DAMPING = 0.3  # Same idea for the tip. Too low and chasing the tip drags the hand off target.
MAX_NUDGE = 0.3  # radians, the biggest joint change in one IK nudge.
MAX_NUDGES = 60  # Give up after this many.
FINAL_NUDGES = 15  # The last few ignore the wanted tip, so position wins.

MAX_CATCH_UP = 40  # physics steps per frame, so a long freeze doesn't cause a big jump

BACKSPACE = 259  # the viewer's code for this key
TURN_KEYS = {"W": (-1, 0), "S": (1, 0), "A": (0, -1), "D": (0, 1)}  # (tip, roll) direction

REACHED = 0.01  # metres
REACHED_ANGLE = np.radians(3)
GREEN, ORANGE, RED = [0.1, 0.9, 0.2, 0.6], [1.0, 0.6, 0.0, 0.6], [1.0, 0.15, 0.1, 0.6]


def load():
    """Load the arm, then add the marker and the blocks."""
    spec = mujoco.MjSpec.from_file(str(SCENE))
    # A mocap body ignores physics: it stays wherever you put it.
    marker = spec.worldbody.add_body(name="marker", mocap=True)
    marker.add_geom(name="marker", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0],
                    rgba=GREEN, contype=0, conaffinity=0)
    for name, (xy, colour) in BLOCKS.items():
        block = spec.worldbody.add_body(name=name, pos=[*xy, BLOCK_HALF])
        block.add_freejoint()
        block.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_HALF] * 3, mass=0.02,
                       rgba=colour)
    draw_grasp_space(spec)
    return spec.compile()


def tip_of(angles):
    """How far the hand tips down from horizontal. These three joints all bend the same way."""
    return angles[1] + angles[2] + angles[3]


class HandIK:
    """Turns "hand here, at this angle" into joint angles, by nudging a pretend arm until it fits."""

    def __init__(self, model):
        self.model = model
        self.scratch = mujoco.MjData(model)  # private copy for "what if" poses, never simulated
        self.site = model.site("gripperframe").id  # the point between the fingertips
        self.qpos = [model.joint(name).qposadr[0] for name in JOINTS]
        self.dofs = [model.joint(name).dofadr[0] for name in JOINTS]
        mujoco.mj_kinematics(model, self.scratch)
        self.shoulder = self.scratch.body("shoulder").xpos.copy()
        self.low, self.high = np.array([model.joint(name).range for name in JOINTS]).T

    def hand_position(self, angles):
        self.scratch.qpos[self.qpos] = angles
        mujoco.mj_kinematics(self.model, self.scratch)
        mujoco.mj_comPos(self.model, self.scratch)
        return self.scratch.site_xpos[self.site].copy()

    def nudge(self, angles, target, tip):
        """Return new angles that bring the hand closer to the target position and tip."""
        error = target - self.hand_position(angles)

        # The Jacobian answers: if this joint turns a little, which way does the hand move?
        jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.scratch, jacobian, None, self.site)
        jacobian = jacobian[:, self.dofs]

        free = np.array([True, True, True, True, False])  # roll is set directly, not solved for
        while True:
            # Run that backwards: which joint turns would produce the hand movement we want?
            usable = jacobian * free
            inverse = usable.T @ np.linalg.inv(usable @ usable.T + DAMPING**2 * np.eye(3))
            change = inverse @ error

            # Then fix the tip using only joint moves that leave the hand where it is,
            # so if both can't be had, position wins.
            spare = np.diag(free.astype(float)) - inverse @ usable
            tip_row = np.array([0.0, 1.0, 1.0, 1.0, 0.0]) @ spare
            tip_error = tip - tip_of(angles + change)
            change += spare @ tip_row * tip_error / (tip_row @ tip_row + TIP_DAMPING**2)
            change *= min(1.0, MAX_NUDGE / max(np.abs(change).max(), 1e-9))

            # A joint already at its limit can't help. Freeze it and let the others do the work.
            stuck = free & (((angles <= self.low) & (change < 0)) | ((angles >= self.high) & (change > 0)))
            if not stuck.any():
                return np.clip(angles + change, self.low, self.high)
            free &= ~stuck

    def solve(self, target, tip, roll):
        """Return the joint angles that best match the wanted position, tip and roll."""
        # Always start from HOME turned to face the target. Starting from the current pose
        # is less work, but the arm can then get trapped in an awkward pose.
        x, y = target[:2] - self.shoulder[:2]
        angles = HOME.copy()
        angles[0] = np.clip(-np.arctan2(y, x), self.low[0], self.high[0])
        angles[4] = roll
        for n in range(MAX_NUDGES):
            if n >= MAX_NUDGES - FINAL_NUDGES:
                tip = tip_of(angles)  # still not settled: accept this tip and just fix the position
            new = self.nudge(angles, target, tip)
            if np.abs(new - angles).max() < 1e-4:
                break
            angles = new
        return new


class Follower:
    """The arm, what we want from its hand, and the physics."""

    def __init__(self):
        self.model = load()
        self.data = mujoco.MjData(self.model)
        self.ik = HandIK(self.model)
        self.motors = [self.model.actuator(name).id for name in JOINTS]
        self.window = None
        self.resets_left = 0
        self.gripper = self.model.actuator("gripper").id
        self.reset()

    def reset(self):
        """Put everything back where it started."""
        mujoco.mj_resetData(self.model, self.data)
        self.tip, self.roll = tip_of(HOME), HOME[4]
        self.grip = self.grip_goal = GRIP_OPEN
        self.goal = self.angles = HOME.copy()
        self.data.qpos[self.ik.qpos] = HOME
        self.data.qpos[self.model.joint("gripper").qposadr[0]] = GRIP_OPEN
        self.data.mocap_pos[0] = self.ik.hand_position(HOME)
        mujoco.mj_forward(self.model, self.data)

    def on_key(self, key):
        """Handle one-off keys: E opens or closes the jaws, Backspace starts over."""
        if self.window is None:
            self.window = glfw.get_current_context()  # lets us ask later which keys are held
        if key == BACKSPACE:
            # The viewer also does its own reset, a frame or so later. Repeat ours to have the last word.
            self.resets_left = 5
        elif key == ord("E"):
            self.grip_goal = GRIP_OPEN if self.grip_goal == GRIP_CLOSED else GRIP_CLOSED

    def turn(self, dt):
        """Rotate the hand while W/S (tip) or A/D (roll) is held down."""
        if self.window is None:  # no key pressed yet
            return
        for letter, (tip, roll) in TURN_KEYS.items():
            if glfw.get_key(self.window, ord(letter)) == glfw.PRESS:
                self.tip = np.clip(self.tip + tip * TURN_SPEED * dt, -np.pi / 2, np.pi / 2)
                self.roll = np.clip(self.roll + roll * TURN_SPEED * dt, self.ik.low[4], self.ik.high[4])

    def aim(self):
        """Work out where the joints should go for the marker's position and the wanted rotation."""
        self.goal = self.ik.solve(self.data.mocap_pos[0], self.tip, self.roll)

    def step(self):
        """Move the motor commands towards the goal at a limited speed, then run the physics."""
        most = MAX_JOINT_SPEED * self.model.opt.timestep
        self.angles = self.angles + np.clip(self.goal - self.angles, -most, most)
        self.grip += np.clip(self.grip_goal - self.grip, -most, most)
        self.data.ctrl[self.motors] = self.angles
        self.data.ctrl[self.gripper] = self.grip
        mujoco.mj_step(self.model, self.data)

    def gaps(self):
        """How far the simulated hand is from what we asked: metres, and radians."""
        actual = self.data.qpos[self.ik.qpos]
        distance = np.linalg.norm(self.data.site_xpos[self.ik.site] - self.data.mocap_pos[0])
        return distance, max(abs(tip_of(actual) - self.tip), abs(actual[4] - self.roll))

    def score(self, block="block1"):
        """Score this moment as the reach task would, for the blue block."""
        hand, body = self.data.site("gripperframe"), self.data.body(block)
        return reach_score(hand.xpos, hand.xmat.reshape(3, 3), self.data.joint("gripper").qpos[0],
                           body.xpos, body.xmat.reshape(3, 3), BLOCK_HALF)

    def colour_marker(self):
        """Show how the hand is doing, and hide the jaw space while the jaws are closed."""
        distance, angle = self.gaps()
        colour = RED if distance > REACHED else ORANGE if angle > REACHED_ANGLE else GREEN
        self.model.geom("marker").rgba[:] = colour
        jaws_open = self.data.joint("gripper").qpos[0] >= JAWS_OPEN
        self.model.site("grasp_space").rgba[3] = 0.25 if jaws_open else 0


class Performance:
    """Averages timings over half a second so the numbers are readable."""

    def __init__(self):
        self.text = ("", "")
        self.restart(0.0)

    def restart(self, sim_time):
        self.began, self.sim_began = time.time(), sim_time
        self.frames, self.computing, self.waiting = 0, 0.0, 0.0

    def add(self, sim_time, computing, waiting):
        self.frames += 1
        self.computing += computing
        self.waiting += waiting
        passed = time.time() - self.began
        if passed >= 0.5:
            self.text = ("frames per second\nsim speed\nphysics + maths\nwaiting on drawing",
                         f"{self.frames / passed:.0f}\n{max(0, sim_time - self.sim_began) / passed:.2f}x\n"
                         f"{self.computing / self.frames * 1000:.1f} ms\n{self.waiting / self.frames * 1000:.1f} ms")
            self.restart(sim_time)


def remove_shortcuts(letters):
    """Stop the viewer using these letters to toggle things like wireframe.

    It has no setting for this. It reads its shortcuts from two tables inside the MuJoCo
    library when a window opens, so blank those entries first.
    """
    library = ctypes.CDLL(str(next(Path(mujoco.__file__).parent.glob("libmujoco.so*"))))
    for name, table in (("mjVISSTRING", mujoco.mjVISSTRING), ("mjRNDSTRING", mujoco.mjRNDSTRING)):
        entries = (ctypes.c_char_p * 3 * len(table)).in_dll(library, name)
        for entry in entries:
            if entry[2] and entry[2].decode() in letters:
                entry[2] = b""


def main():
    follower = Follower()
    model, data = follower.model, follower.data
    print(
        "Ctrl + right mouse drag          move the ball up/down and sideways\n"
        "Ctrl + Shift + right mouse drag  move the ball flat\n"
        "W / S (hold)                     tip the hand up / down\n"
        "A / D (hold)                     roll the hand\n"
        "E                                open / close the jaws\n"
        "Backspace                        start over\n"
        "Ball: green = there, orange = right place but wrong angle, red = can't reach or still moving"
    )
    remove_shortcuts("WASDE")
    other_threads = threading.enumerate()
    with mujoco.viewer.launch_passive(model, data, key_callback=follower.on_key) as viewer:
        viewer.cam.lookat[:] = [0.2, 0, 0.12]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.95, 130, -20
        with viewer.lock():
            # Each of these redraws the whole arm, which is slow under WSL.
            # Turn them back on under Rendering in the left panel.
            viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        performance = Performance()
        previous = time.time()
        while viewer.is_running():
            # Simulate however much time really passed, so slow drawing doesn't mean slow motion.
            started = time.time()
            owed = min(started - previous, MAX_CATCH_UP * model.opt.timestep)
            steps = int(owed / model.opt.timestep)
            previous = started - (owed - steps * model.opt.timestep)  # carry the remainder over
            if follower.resets_left > 0:
                follower.reset()
                follower.resets_left -= 1
            follower.turn(steps * model.opt.timestep)
            follower.aim()
            for _ in range(steps):
                follower.step()
            follower.colour_marker()
            closeness, inside = follower.score()
            computed = time.time()

            # Everything below can be held up by the window drawing the last frame.
            with viewer.lock():
                # Keep the marker selected: the jaws hide it, so it is hard to click.
                viewer.perturb.select = model.body("marker").id
            size = mujoco.mjtFontScale.mjFONTSCALE_150
            viewer.set_texts([
                (size, mujoco.mjtGridPos.mjGRID_TOPLEFT, "SCORE (blue block)\ncloseness\ninside jaws",
                 f"{closeness + inside:.2f} / 2\n{closeness:.2f}\n{inside:.2f}"),
                (size, mujoco.mjtGridPos.mjGRID_TOPRIGHT, *performance.text),
            ])
            viewer.sync()
            performance.add(data.time, computed - started, time.time() - computed)
            time.sleep(max(0, 1 / 60 - (time.time() - started)))
    # Let the window's thread finish, or MuJoCo can crash while Python shuts down.
    for thread in threading.enumerate():
        if thread not in other_threads:
            thread.join(5)


if __name__ == "__main__":
    main()
