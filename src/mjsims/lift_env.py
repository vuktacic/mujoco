"""The grab-and-lift task: everything in the reach task, plus control of the jaws and points for lifting."""

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task

from mjsims.follow import BLOCK_HALF, GRIP_OPEN
from mjsims.reach_env import (HAND, TABLE_PUSH, JointNudgeCfg, _jaws_open, block_from_hand, closeness, inside,
                              reach_env_cfg, reach_rl_cfg)
from mjsims.reach_score import GRASP_HALF

LIFT_FULL = 0.10  # metres off the table for full lift points. Temporary: carrying will aim for a spot instead.
LEVEL_FROM = 0.03  # metres off the table before keeping level counts
LEVEL_NONE = 45.0  # degrees of tilt where the level points run out
JAWS_ON_BLOCK = 0.16  # radians, the jaw angle when they are shut on a block
TOUCH = 0.5  # newtons from a jaw before it counts as touching the block


def _jaw_touch(name, body):
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="body", pattern=body, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="block", entity="block"),
        fields=("force",),
        reduce="netforce",
    )


JAW_TOUCHES = (_jaw_touch("fixed_jaw_touch", "gripper"), _jaw_touch("moving_jaw_touch", "moving_jaw_so101_v1"))


def between_jaws(env, asset_cfg=HAND):
    """Is the block's centre in the space between the jaws?"""
    half = torch.tensor(GRASP_HALF, device=env.device, dtype=torch.float)
    return (block_from_hand(env, asset_cfg).abs() <= half).all(dim=1)


def held(env, asset_cfg=HAND):
    """Is the block between the jaws with both of them touching it?"""
    fixed, moving = (env.scene[touch.name].data.force.norm(dim=2).squeeze(1) > TOUCH for touch in JAW_TOUCHES)
    return between_jaws(env, asset_cfg) & fixed & moving


def height(env):
    """How far the block is off the table, in metres."""
    return env.scene["block"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - BLOCK_HALF


def tilt(env):
    """How far the block is from lying flat on any of its faces, in degrees."""
    x, y, z, w = env.scene["block"].data.root_link_quat_w[:, [1, 2, 3, 0]].unbind(dim=1)
    # How much each of the block's own axes points straight up. Lying flat, one of them is 1.
    up = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=1)
    return up.abs().amax(dim=1).clamp(max=1).acos().rad2deg()


# --- What earns points ---


def reach(env, asset_cfg, part):
    """One part of the reach score. Closing the jaws loses it, unless the block is between them."""
    return part * (_jaws_open(env) | between_jaws(env, asset_cfg))


def reach_closeness(env, asset_cfg=HAND):
    return reach(env, asset_cfg, closeness(env, asset_cfg, any_jaws=True))


def reach_inside(env, asset_cfg=HAND):
    # Shutting the jaws drags the block partly out of the see-through box, so a held block counts as fully inside.
    return reach(env, asset_cfg, torch.where(held(env, asset_cfg), 1.0, inside(env, asset_cfg, any_jaws=True)))


def grip(env, asset_cfg=HAND):
    """Grows as the jaws close around a block, and is full once both touch it. A trail from reaching to lifting."""
    robot = env.scene["robot"]
    jaw = robot.data.joint_pos[:, robot.find_joints("gripper")[0]].squeeze(1)
    closed = ((GRIP_OPEN - jaw) / (GRIP_OPEN - JAWS_ON_BLOCK)).clamp(0, 1)
    return torch.where(held(env, asset_cfg), 1.0, closed * between_jaws(env, asset_cfg))


def lift(env, asset_cfg=HAND):
    return (height(env) / LIFT_FULL).clamp(0, 1) * held(env, asset_cfg)


def level(env, asset_cfg=HAND):
    return (1 - tilt(env) / LEVEL_NONE).clamp(min=0) * held(env, asset_cfg) * (height(env) > LEVEL_FROM)


def lift_env_cfg(play=False):
    cfg = reach_env_cfg(play)
    cfg.scene.sensors = (TABLE_PUSH, *JAW_TOUCHES)
    cfg.actions = {"joints": JointNudgeCfg(entity_name="robot", moves_jaws=True)}
    cfg.rewards = {
        "closeness": RewardTermCfg(func=reach_closeness, weight=1.0, params={"asset_cfg": HAND}),
        "inside": RewardTermCfg(func=reach_inside, weight=1.0, params={"asset_cfg": HAND}),
        "grip": RewardTermCfg(func=grip, weight=1.0, params={"asset_cfg": HAND}),
        "lift": RewardTermCfg(func=lift, weight=2.0, params={"asset_cfg": HAND}),
        "level": RewardTermCfg(func=level, weight=1.0, params={"asset_cfg": HAND}),
        "pressing": cfg.rewards["pressing"],
    }
    return cfg


def lift_rl_cfg():
    cfg = reach_rl_cfg()
    cfg.experiment_name = "lift"
    return cfg


register_mjlab_task(task_id="Mjsims-Lift", env_cfg=lift_env_cfg(), play_env_cfg=lift_env_cfg(play=True),
                    rl_cfg=lift_rl_cfg())
