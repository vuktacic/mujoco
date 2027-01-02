"""What the camera on the wrist can see, worked out from geometry. Drawing real pictures for thousands of arms is too slow."""

import math

import torch

from mjsims.follow import BLOCK_HALF

WIDE = 4 / 3  # the picture's width over its height
CORNERS_NEEDED = 3  # of a block's 8 corners in the picture with no other block in front, for the block to count as seen
NOT_BEHIND = 0.02  # metres in front of the lens where things start to count


def in_picture(points, camera_pos, camera_rot, view):
    """Which points (arms, points, 3) fall inside the picture. view: the camera's angle from top to bottom, in radians."""
    x, y, back = torch.einsum("nij,nki->nkj", camera_rot, points - camera_pos[:, None]).unbind(dim=2)
    edge = -back * math.tan(view / 2)  # cameras look along their negative z
    return (back < -NOT_BEHIND) & (y.abs() < edge) & (x.abs() < edge * WIDE)


def blocks_seen(places, turns, camera_pos, camera_rot, view):
    """Which blocks the camera sees. places (arms, blocks, 3), turns (arms, blocks, 3, 3). The arm itself never hides any."""
    blocks = places.shape[1]
    signs = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], device=places.device) * BLOCK_HALF
    corners = places[:, :, None] + torch.einsum("nbij,kj->nbki", turns, signs)
    shown = in_picture(corners.flatten(1, 2), camera_pos, camera_rot, view).unflatten(1, (blocks, 8))
    # Follow the line from the lens to each corner, from inside each other block's own axes
    start = torch.einsum("nbij,nbi->nbj", turns, camera_pos[:, None] - places)[:, None, None]
    line = torch.einsum("noij,nbkoi->nbkoj", turns, corners[:, :, :, None] - places[:, None, None]) - start
    line = torch.where(line.abs() < 1e-6, 1e-6, line)
    half = BLOCK_HALF * 0.98  # so touching blocks don't hide each other's shared corners
    one, two = (-half - start) / line, (half - start) / line
    enter, leave = torch.minimum(one, two).amax(dim=4), torch.maximum(one, two).amin(dim=4)
    in_front = (enter < leave) & (leave > 0) & (enter < 1)
    in_front &= ~torch.eye(blocks, dtype=torch.bool, device=places.device)[None, :, None]  # its own far corners are fine
    return (shown & ~in_front.any(dim=3)).sum(dim=2) >= CORNERS_NEEDED
