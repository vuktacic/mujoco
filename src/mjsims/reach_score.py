"""The score for "get the open jaws around the block"."""

import mujoco
import numpy as np

# The space between the open jaws: a box fixed to the hand, in metres.
# Axes are the hand's own: x along the fingers, y across their width, z from one jaw to the other.
GRASP_CENTRE = np.array([-0.012, 0.0, 0.0095])  # reaches just past the fingertips
GRASP_HALF = np.array([0.018, 0.018, 0.0285])

JAWS_OPEN = 0.5  # radians. Below this the jaws aren't open, so the space doesn't exist.
FAR = 0.80  # metres. Closeness falls evenly from 1 at the block to 0 here, further than the arm can ever be.

# Points spread evenly through a block, from -1 to 1 on each axis
_STEPS = np.linspace(-0.9, 0.9, 6)
_SAMPLES = np.stack(np.meshgrid(_STEPS, _STEPS, _STEPS), axis=-1).reshape(-1, 3)


def reach_score(hand_pos, hand_rot, jaw_angle, block_pos, block_rot, block_half):
    """Return (closeness, inside), each from 0 to 1. The total score is their sum.

    closeness: how near the centre of the jaw space is to the centre of the block.
    inside: how much of the block is inside the jaw space.
    """
    if jaw_angle < JAWS_OPEN:
        return 0.0, 0.0
    centre = hand_pos + hand_rot @ GRASP_CENTRE
    closeness = max(0.0, 1 - np.linalg.norm(block_pos - centre) / FAR)

    points = block_pos + (_SAMPLES * block_half) @ block_rot.T
    in_hand = (points - hand_pos) @ hand_rot  # the same points, seen from the hand
    inside = np.all(np.abs(in_hand - GRASP_CENTRE) <= GRASP_HALF, axis=1).mean()
    return float(closeness), float(inside)


def draw_grasp_space(spec):
    """Add a see-through box to the hand showing the space between the open jaws."""
    hand = spec.site("gripperframe")
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, hand.quat / np.linalg.norm(hand.quat))
    hand.parent.add_site(name="grasp_space", type=mujoco.mjtGeom.mjGEOM_BOX, size=GRASP_HALF,
                         pos=hand.pos + rotation.reshape(3, 3) @ GRASP_CENTRE, quat=hand.quat,
                         rgba=[1, 1, 1, 0.25])
