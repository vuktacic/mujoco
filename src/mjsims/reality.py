"""What a real arm adds to the simulation: everything arrives late, positions are seen slightly wrong, gears have slack,
and no two arms are equally strong or grippy. Each attempt (or each simulated arm) gets its own random amounts,
so the brain has to cope with all of them. Only the brain's own inputs are spoiled: the points, and the second network
that is used only in training, still see the truth."""

import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from mjsims.carry_env import STACK_NAMES, stack_blocks
from mjsims.follow import BLOCK_HALF
from mjsims.reach_env import GRASP_CENTRE, MOST_LATE, _hand_and_block

# Delay, new for each attempt
COMMANDS_LATE = 6  # up to this many physics steps of 5 ms until a command reaches the servos, so 0 to 30 ms
SIGHT_LATE = 3  # up to this many decisions of 20 ms until a block's position reaches the brain, so 0 to 60 ms

# Errors in where the blocks seem to be, in metres for each direction (one standard deviation)
WRONG_TOGETHER = 0.002  # everything shifted the same way: a slightly misplaced camera. New for each attempt.
WRONG_APART = 0.0015  # the block and the stack each by their own amount. New for each block.
SHAKE = 0.001  # new for each decision
WRONG_TURN, SHAKE_TURN = np.radians(2), np.radians(1)  # the same for which way they're turned

# The arm
SLACK = (np.radians(0.2), np.radians(0.45))  # gear slack each way. Datasheet: 0.5 degrees in all, measured: up to 0.87.
ANGLE_WRONG = np.radians(1)  # each joint's zero point can be this far off
FORCE = (0.8, 1.05)  # times the 12 V servo's force. Supplies sag under load.
DRAG = (0.8, 1.25)  # times the joints' own friction
JAW_GRIP = (0.5, 1.1)  # times the jaws' friction
WEIGHT = 0.35  # blocks weigh from half to twice 20 grams: e^(-2 x this) to e^(2 x this)

# Training can start easy and ramp up to all of the delays and errors above. Thrown in at full strength, a brain would fail
# most of the time, and then not placing the block at all pays best.
RAMP = 0  # decisions until full strength. Zero is full strength from the start.


def strength(env):
    return min(1.0, env.common_step_counter / RAMP) if RAMP else 1.0


class Eyes:
    """What the brain gets told about where the blocks are: a little late and a little wrong."""

    def __init__(self, env):
        n, device = env.num_envs, env.device
        self.past = torch.zeros(SIGHT_LATE + 1, n, 2, 7, device=device)  # newest first: block and stack top, place and turn
        self.late = torch.zeros(n, dtype=torch.long, device=device)
        self.together, self.apart = torch.zeros(n, 1, 3, device=device), torch.zeros(n, 2, 3, device=device)
        self.turned = torch.zeros(n, 2, device=device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)  # blocks that just appeared have no past
        self.looked_at, self.places, self.turns = -1, None, None

    def misjudge(self, env_ids, amount):
        """New errors for these arms' blocks."""
        self.apart[env_ids] = torch.randn(len(env_ids), 2, 3, device=self.apart.device) * WRONG_APART * amount
        self.turned[env_ids] = torch.randn(len(env_ids), 2, device=self.apart.device) * WRONG_TURN * amount
        self.fresh[env_ids] = True
        self.looked_at = -1

    def look(self, env):
        """Places (arms, 2, 3) and rotation matrices (arms, 2, 3, 3) of the block and of the stack's top block, as seen."""
        if self.looked_at == env.common_step_counter:
            return self.places, self.turns
        poses = torch.stack([torch.cat([env.scene[name].data.root_link_pos_w, env.scene[name].data.root_link_quat_w], dim=1)
                             for name in ("block", *STACK_NAMES)], dim=1)
        arms = torch.arange(env.num_envs, device=env.device)
        now = torch.stack([poses[:, 0], poses[arms, stack_blocks(env)]], dim=1)
        self.past = torch.cat([now[None], self.past[:-1]])
        self.past[:, self.fresh] = now[self.fresh]
        self.fresh[:] = False
        seen = self.past[self.late, arms]
        self.places = seen[:, :, :3] + self.together + self.apart + torch.randn_like(self.apart) * SHAKE * strength(env)
        turn = self.turned + torch.randn_like(self.turned) * SHAKE_TURN * strength(env)
        cos, sin, no, one = turn.cos(), turn.sin(), torch.zeros_like(turn), torch.ones_like(turn)
        about_up = torch.stack([cos, -sin, no, sin, cos, no, no, no, one], dim=2).unflatten(2, (3, 3))
        self.turns = about_up @ matrix_from_quat(seen[:, :, 3:].reshape(-1, 4)).unflatten(0, (-1, 2))
        self.looked_at = env.common_step_counter
        return self.places, self.turns


def eyes(env):
    if not hasattr(env, "_eyes"):
        env._eyes = Eyes(env)
    return env._eyes


def new_conditions(env, env_ids):
    """Each attempt gets its own delays, errors and gear slack."""
    n, device, sight, term = len(env_ids), env.device, eyes(env), env.action_manager.get_term("joints")
    amount = strength(env)
    sight.late[env_ids] = (torch.rand(n, device=device) * (SIGHT_LATE * amount + 1)).long()
    sight.together[env_ids] = torch.randn(n, 1, 3, device=device) * WRONG_TOGETHER * amount
    sight.misjudge(env_ids, amount)
    term.late[env_ids] = (torch.rand(n, device=device) * (COMMANDS_LATE * amount + 1)).long()
    term.slack[env_ids] = torch.empty(n, term.slack.shape[1], device=device).uniform_(*SLACK)


# --- The brain's inputs, as seen instead of as they are ---


def _from_hand(env, hand_cfg, which, up=0.0):
    hand_pos, hand_rot, _, _ = _hand_and_block(env, hand_cfg)
    place = eyes(env).look(env)[0][:, which] + torch.tensor([0, 0, up], device=env.device)
    return torch.einsum("nij,ni->nj", hand_rot, place - hand_pos) - torch.tensor(
        GRASP_CENTRE, device=env.device, dtype=torch.float)


def _turn_from_hand(env, hand_cfg, which):
    _, hand_rot, _, _ = _hand_and_block(env, hand_cfg)
    return (hand_rot.transpose(1, 2) @ eyes(env).look(env)[1][:, which])[:, :, :2].flatten(1)


def seen_close_up(env, close_up, looks_resting):
    """The close-up inputs, worked out from what is seen."""
    places, turns = eyes(env).look(env)
    away = places[:, 0] - places[:, 1] - torch.tensor([0, 0, 2 * BLOCK_HALF], device=env.device)
    return torch.cat([torch.tanh(away / close_up), looks_resting(env, away, places[:, 1], turns[:, 0])[:, None].float()], dim=1)


def add_reality(cfg, hand, close_up, looks_resting):
    """Spoil the brain's inputs and randomize the arms. The true inputs stay for the second network."""
    sees = cfg.observations["actor"].terms
    sees["joint_angles"] = ObservationTermCfg(func=mdp.joint_pos_rel, params={"biased": True})
    for name, func, params in (
            ("block_position", _from_hand, {"which": 0}), ("block_rotation", _turn_from_hand, {"which": 0}),
            ("spot_position", _from_hand, {"which": 1, "up": 2 * BLOCK_HALF}), ("stack_rotation", _turn_from_hand, {"which": 1})):
        sees[name] = ObservationTermCfg(func=func, params={"hand_cfg": hand} | params)  # same name, so same place in the list
    sees["close_up"] = ObservationTermCfg(func=seen_close_up, params={"close_up": close_up, "looks_resting": looks_resting})
    robot = lambda **parts: SceneEntityCfg("robot", **parts)
    once = {  # set once for each simulated arm
        "strength": (dr.pd_gains, {"asset_cfg": robot(), "kp_range": FORCE, "kd_range": (1.0, 1.0)}),
        "most_force": (dr.effort_limits, {"asset_cfg": robot(), "effort_limit_range": FORCE}),
        "drag": (dr.joint_damping, {"asset_cfg": robot(), "ranges": DRAG, "operation": "scale"}),
        "angle_wrong": (dr.encoder_bias, {"asset_cfg": robot(), "bias_range": (-ANGLE_WRONG, ANGLE_WRONG)}),
        "jaw_grip": (dr.geom_friction, {"asset_cfg": robot(geom_names=(".*",)), "ranges": JAW_GRIP, "operation": "scale",
                                        "shared_random": True}),
    } | {f"{name}_weight": (dr.pseudo_inertia, {"asset_cfg": SceneEntityCfg(name, body_names=(".*",)),
                                                "alpha_range": (-WEIGHT, WEIGHT)}) for name in ("block", *STACK_NAMES)}
    for name, (func, params) in once.items():
        cfg.events[name] = EventTermCfg(func=func, mode="startup", params=params)
    cfg.events["new_conditions"] = EventTermCfg(func=new_conditions, mode="reset")


assert COMMANDS_LATE <= MOST_LATE
