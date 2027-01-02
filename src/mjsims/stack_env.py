"""The whole job: everything in the carry task, plus points for putting the block down, letting go and backing away."""

from functools import cache
from pathlib import Path

import torch
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.utils.lab_api.math import matrix_from_quat

from mjsims.carry_env import (CARRY_FAR, FINISH_FAR, STACK_GAP, STACK_NAMES, TALLEST, _put_down, _random_spots,
                              carry_env_cfg, carry_rl_cfg, distance_to_zone, place_everything, spot, stack_blocks,
                              stack_top, standing)
from mjsims.follow import BLOCK_HALF, GRIP_CLOSED
from mjsims.lift_env import (JAW_TOUCHES, LEVEL_NONE, TOUCH, grip, height, held, reach_closeness,
                             reach_inside, tilt)
from mjsims.reach_env import BLOCK_FAR, BLOCK_NEAR, HAND, _hand_and_block, block_from_hand
from mjsims.reach_score import JAWS_OPEN
from mjsims.reality import add_reality, eyes, found, memory

SETTLE = 0.03  # metres from the resting spot where the settling points have dropped to about a quarter
JUST_PLACED = 0.30  # share of attempts that start with the block already on the stack, so the ending is learned first
AROUND_BLOCK = 0.25  # share that start with the open jaws around the loose block on the table, so grabbing is found early
ENDING_SECONDS = 1.5  # and how long the ones from the ending last. Short, so more of the practice is about the ending itself.
MOMENTS = Path(__file__).parents[2] / "logs/moments.pt"  # recorded moments from an earlier brain doing the job
TALL = 0.25  # share that get the tallest stack on top of the even mix, as most of its falls are there
BESIDE = 0.25  # share with the block right beside the stack. It has to get a dropped block back without hitting the stack.
FROM_MOMENT = 0.0  # share of attempts that start from one of those
MOMENT_SECONDS = 3.0  # and how long those last
TWIST_FREE = 0.5  # share of the wrist's turning range that is free to use. A block looks the same every quarter turn.

NEAR = 0.08  # metres from the jaws to the block where the steep closeness points have dropped to about a quarter

# When the block counts as resting on the stack, whether or not the jaws are still around it
REST_SIDE = 0.012  # metres off centre. Past 0.015 it would tip off.
REST_LOW, REST_HIGH = 0.003, 0.006  # metres below and above the height where it rests
REST_TILT = 20.0  # degrees. Once let go, it drops flat.

CLEAR_FULL = 0.08  # metres between the middle of the jaws and the block for full backing-away points
CLEAR_ENOUGH = 0.06  # metres, so the fingertips are off the block
STILL, STILL_TURN = 0.03, 0.5  # metres and radians a second

CLOSE_UP = 0.01  # metres. The other inputs are scaled for the whole table, where a few millimetres hardly show.

# Too big a charge and it would rather hold the block for ever than risk placing it. Holding is worth about 44 points
# over the next 2 s and stacked about 74, so with both charges placing pays off from about 72% success. Keep that below
# what the brain manages on the tallest stack (83% when these were added).
KNOCKED_OVER = 20.0  # points lost, once
SHOVE_COST = 200.0  # points for each metre the stack is pushed. A clean placement moves it 0 to 6 mm, a fall about 60.
SHOVE_FREE = 0.01  # metres a second the stack may move for free, for settling
SHOVE_MOST = 0.5  # and the most that counts, so one violent moment can't swamp everything else

# Points for seeing something with the wrist camera for the first time. By the time it looks for the stack it usually holds
# the block, which pays about 13 points a second by itself, so that one has to be worth more.
FOUND_BLOCK, FOUND_TOP = 5.0, 20.0

# Several blocks in one attempt
NEXT_AFTER = 15  # decisions (0.3 s) the block must stay stacked before the next one appears
ANOTHER_SECONDS = 1.5  # a finished block pays this many seconds of full points at once
NEXT_FROM_HAND = 0.10  # metres from the hand where the next block may appear


def _rests(away, tilted):
    return ((away[:, :2].norm(dim=1) < REST_SIDE) & (away[:, 2] > -REST_LOW) & (away[:, 2] < REST_HIGH)
            & (tilted < REST_TILT))


def resting(env):
    """Is the block sitting on top of the standing stack?"""
    return _rests(env.scene["block"].data.root_link_pos_w - spot(env), tilt(env)) & standing(env)


def looks_resting(away, block_rot):
    """Is the block on top of the highest stack block seen so far? That's as much as the brain can tell."""
    tilted = torch.rad2deg(torch.acos(block_rot[:, 2].abs().amax(dim=1).clamp(max=1)))
    return _rests(away, tilted)


def untouched(env):
    """Is neither jaw touching the block?"""
    return torch.stack([env.scene[touch.name].data.force.norm(dim=2).squeeze(1) < TOUCH
                        for touch in JAW_TOUCHES]).all(dim=0)


def hand_away(env, asset_cfg=HAND):
    return block_from_hand(env, asset_cfg).norm(dim=1)


def stacked(env, asset_cfg=HAND):
    """The strict test: resting on the stack by itself, nearly still, with the hand clear of it."""
    block = env.scene["block"].data
    still = (block.root_link_lin_vel_w.norm(dim=1) < STILL) & (block.root_link_ang_vel_w.norm(dim=1) < STILL_TURN)
    return resting(env) & untouched(env) & still & (hand_away(env, asset_cfg) > CLEAR_ENOUGH)


# --- What earns points. Resting on the stack keeps everything earned by holding, so letting go never costs anything. ---


def or_resting(env, asset_cfg, func):
    """Another task's points, kept in full once the block rests on the stack."""
    return torch.where(resting(env), 1.0, func(env, asset_cfg))


def near(env, asset_cfg):
    """Closeness again, but steep over the last stretch. The plain one is spread over 80 cm, too faint next to stacking."""
    return 1 - torch.tanh(hand_away(env, asset_cfg) / NEAR)


def _in_place(env, asset_cfg):
    return held(env, asset_cfg) | resting(env)


def lift(env, asset_cfg=HAND):
    return (height(env) / (2 * BLOCK_HALF * stack_blocks(env))).clamp(0, 1) * _in_place(env, asset_cfg)


def level(env, asset_cfg=HAND):
    return (1 - tilt(env) / LEVEL_NONE).clamp(min=0) * _in_place(env, asset_cfg) * (height(env) > BLOCK_HALF)


def carry(env, asset_cfg, far):
    """A straight line, full in the volume above the stack."""
    return (1 - distance_to_zone(env) / far).clamp(min=0) * _in_place(env, asset_cfg) * standing(env)


def settle(env, asset_cfg=HAND):
    """Peaks at the resting spot itself, and gets steep close to it."""
    away = (env.scene["block"].data.root_link_pos_w - spot(env)).norm(dim=1)
    return (1 - torch.tanh(away / SETTLE)) * _in_place(env, asset_cfg) * standing(env)


def let_go(env):
    """Opening the jaws around a block that rests on the stack. Goes by the command, so easing off the squeeze already pays."""
    command = env.action_manager.get_term("joints").jaw_command.squeeze(1)
    return ((command - GRIP_CLOSED) / (JAWS_OPEN - GRIP_CLOSED)).clamp(0, 1) * resting(env)


def back_away(env, asset_cfg=HAND):
    return (hand_away(env, asset_cfg) / CLEAR_FULL).clamp(0, 1) * resting(env) * untouched(env)


def _attempt(env):
    """What to remember about each attempt: blocks stacked in it, how long the last one has stood, and its time limit."""
    if not hasattr(env, "_already_stacked"):
        for name in ("_already_stacked", "_stacked_for", "_time_limit", "_just_joined"):
            setattr(env, name, torch.zeros(env.num_envs, device=env.device))
    return env


def already_stacked(env):
    """Blocks stacked earlier in this attempt."""
    return _attempt(env)._already_stacked


def another(env):
    """Once per block, when it joins the stack and the next one appears. Makes up for losing the finished block's points."""
    return _attempt(env)._just_joined / env.step_dt


def fell(env):
    return ~standing(env)


def knocked_over(env):
    """Once, when the stack falls."""
    return fell(env) / env.step_dt


def shoved(env):
    """Speed of the fastest block in the stack, metres a second. Added up over time it's how far the stack got pushed."""
    speeds = torch.stack([env.scene[name].data.root_link_lin_vel_w.norm(dim=1) for name in STACK_NAMES], dim=1)
    part = torch.arange(TALLEST, device=env.device) < stack_blocks(env)[:, None]
    speed = (speeds * part).amax(dim=1)
    return torch.where(speed > SHOVE_FREE, speed, 0).clamp(max=SHOVE_MOST)


def cut_short(env):
    return env.episode_length_buf >= _attempt(env)._time_limit / env.step_dt


def overreach(env):
    """Asking a joint to go faster than it can, or past its limit. Free, it drifts far past, where small tries do nothing."""
    return env.action_manager.get_term("joints").wasted.square().sum(dim=1)


def twist(env):
    """Turning the wrist far to one side: 0 while in the free part of its range, 1 at the limit."""
    term = env.action_manager.get_term("joints")
    return ((term.command[:, 4].abs() / term.high[:, 4] - TWIST_FREE) / (1 - TWIST_FREE)).clamp(0, 1)


# --- What it sees, on top of the carry task ---


def command_gap(env):
    """How far each joint's command is from where the joint is. It shows how hard the jaws squeeze and how much the arm sags."""
    term = env.action_manager.get_term("joints")
    return term.commands() - env.scene["robot"].data.joint_pos[:, term.joints + term.jaw]


def earlier_actions(env):
    """The two actions before the last one. With a delay, these may still be on their way to the servos."""
    return env.action_manager.get_term("joints").earlier.flatten(1)


def stack_rotation_from_hand(env, asset_cfg):
    """Which way the stack's top block is turned, as the hand sees it."""
    _, hand_rot, _, _ = _hand_and_block(env, asset_cfg)
    turns = torch.stack([env.scene[name].data.root_link_quat_w for name in STACK_NAMES], dim=1)
    top = turns[torch.arange(env.num_envs, device=env.device), stack_blocks(env) - 1]
    return (hand_rot.transpose(1, 2) @ matrix_from_quat(top))[:, :, :2].flatten(1)


def close_up(env):
    """The block's place relative to its resting spot, magnified for the last centimetre, and whether it counts as resting."""
    away = env.scene["block"].data.root_link_pos_w - spot(env)
    return torch.cat([torch.tanh(away / CLOSE_UP), resting(env)[:, None].float()], dim=1)


# --- Starting, and going again ---


@cache
def moments(device):
    return torch.load(MOMENTS, map_location=device)


def snapshot(env):
    """Everything needed to pick up from this moment later. One row per arm."""
    robot, term = env.scene["robot"].data, env.action_manager.get_term("joints")
    rows = [robot.joint_pos, robot.joint_vel, term.commands(), stack_blocks(env)[:, None].float()]
    for name in ("block", *STACK_NAMES):
        block = env.scene[name].data
        rows += [block.root_link_pos_w - env.scene.env_origins, block.root_link_quat_w, block.root_link_vel_w]
    return torch.cat(rows, dim=1)


def start_from_moment(env, env_ids):
    rows = moments(env.device)
    rows = rows[torch.randint(len(rows), (len(env_ids),), device=env.device)]
    angles, speeds, commands, blocks, *objects = rows.split([6, 6, 6, 1, 13, 13, 13, 13], dim=1)
    env.scene["robot"].write_joint_state_to_sim(angles, speeds, env_ids=env_ids)
    env.start_commands[env_ids] = commands
    stack_blocks(env)[env_ids] = blocks.squeeze(1).long()
    for name, state in zip(("block", *STACK_NAMES), objects):
        state = state.clone()
        state[:, :3] += env.scene.env_origins[env_ids]
        env.scene[name].write_root_state_to_sim(state, env_ids=env_ids)


def start_over(env, env_ids, just_placed, around_block, from_moment, tall, beside):
    _attempt(env)._already_stacked[env_ids] = env._just_joined[env_ids] = 0
    ending = place_everything(env, env_ids, just_placed, around_block, tall, beside)
    env._time_limit[env_ids] = torch.where(ending, ENDING_SECONDS, torch.inf)
    if from_moment > 0:
        if not hasattr(env, "start_commands"):
            env.start_commands = torch.full((env.num_envs, 6), torch.nan, device=env.device)
        env.start_commands[env_ids] = torch.nan
        chosen = env_ids[torch.rand(len(env_ids), device=env.device) < from_moment]
        if len(chosen):
            start_from_moment(env, chosen)
            env._time_limit[chosen] = MOMENT_SECONDS
    env._stacked_for[env_ids] = 0


def next_block(env, env_ids, asset_cfg):
    """Once the block has stayed stacked for a moment, count it as part of the stack and put out another one."""
    _attempt(env)._just_joined[:] = 0
    env._stacked_for[:] = torch.where(stacked(env, asset_cfg), env._stacked_for + 1, 0)
    done = ((env._stacked_for >= NEXT_AFTER) & (stack_blocks(env) < TALLEST)).nonzero().flatten()
    if len(done) == 0:
        return
    block, top, blocks = env.scene["block"].data, stack_top(env)[done], stack_blocks(env)[done]
    state = torch.zeros(len(done), 13, device=env.device)
    state[:, :3], state[:, 3:7] = block.root_link_pos_w[done], block.root_link_quat_w[done]
    hand = env.scene["robot"].data.site_pos_w[done][:, asset_cfg.site_ids].squeeze(1)[:, :2] - env.scene.env_origins[done, :2]
    place = top[:, :2] - env.scene.env_origins[done, :2]
    for level in range(1, TALLEST):  # a waiting stack block takes the place of the one just stacked
        mine = blocks == level
        if mine.any():
            env.scene[STACK_NAMES[level]].write_root_state_to_sim(state[mine], env_ids=done[mine])
    tries = _random_spots(env, (len(done), 64), BLOCK_NEAR, BLOCK_FAR)
    clear = ((tries - place[:, None]).norm(dim=2) > STACK_GAP) & ((tries - hand[:, None]).norm(dim=2) > NEXT_FROM_HAND)
    turn = (torch.rand(len(done), device=env.device) - 0.5) * torch.pi / 2
    _put_down(env, done, "block", tries[torch.arange(len(done), device=env.device), clear.int().argmax(dim=1)], turn, 0)
    stack_blocks(env)[done] += 1
    env._already_stacked[done] += 1
    env._stacked_for[done] = 0
    env._just_joined[done] = 1
    eyes(env).another(env, done)


# --- Putting it together ---


def stack_env_cfg(play=False, in_a_row=False, real=True):
    cfg = carry_env_cfg(play)
    hand = {"asset_cfg": HAND}
    for group in cfg.observations.values():
        group.terms["stack_rotation"] = ObservationTermCfg(func=stack_rotation_from_hand, params=dict(hand))
        group.terms["command_gap"] = ObservationTermCfg(func=command_gap)
        group.terms["close_up"] = ObservationTermCfg(func=close_up)
        group.terms["earlier_actions"] = ObservationTermCfg(func=earlier_actions)
        group.terms["memory"] = ObservationTermCfg(func=memory, params={"real": real})
    if real:
        add_reality(cfg, HAND, CLOSE_UP, looks_resting)
    cfg.events["place_everything"] = EventTermCfg(func=start_over, mode="reset",
                                                  params={"just_placed": 0.0 if play else JUST_PLACED,
                                                          "around_block": 0.0 if play else AROUND_BLOCK,
                                                          "from_moment": 0.0 if play else FROM_MOMENT,
                                                          "tall": 0.0 if play else TALL,
                                                          "beside": 0.0 if play else BESIDE})
    points = {  # most it can earn, and how
        "closeness": (1.0, or_resting, {**hand, "func": reach_closeness}),
        "inside": (1.0, or_resting, {**hand, "func": reach_inside}),
        "near": (3.0, or_resting, {**hand, "func": near}),
        "grip": (3.0, or_resting, {**hand, "func": grip}),
        "lift": (4.0, lift, hand),
        "level": (1.0, level, hand),
        "carry": (2.0, carry, {**hand, "far": CARRY_FAR}),
        "finish": (3.0, carry, {**hand, "far": FINISH_FAR}),
        "settle": (6.0, settle, hand),
        "let_go": (4.0, let_go, {}),
        "back_away": (3.0, back_away, hand),
        "stacked": (6.0, stacked, hand),
    }
    cfg.rewards = {name: RewardTermCfg(func=func, weight=most, params=dict(params))
                   for name, (most, func, params) in points.items()} | {
                       "pressing": cfg.rewards["pressing"], "overreach": RewardTermCfg(func=overreach, weight=-0.1),
                       "twist": RewardTermCfg(func=twist, weight=-1.0),
                       "knocked_over": RewardTermCfg(func=knocked_over, weight=-KNOCKED_OVER),
                       "shoved": RewardTermCfg(func=shoved, weight=-SHOVE_COST)}
    cfg.terminations["fell"] = TerminationTermCfg(func=fell)  # nothing left to win, and it loses all later points
    cfg.terminations["ending_over"] = TerminationTermCfg(func=cut_short, time_out=True)
    cfg.metrics = {"held": MetricsTermCfg(func=held, params=dict(hand)), "resting": MetricsTermCfg(func=resting), "stacked": MetricsTermCfg(func=stacked, params=dict(hand))}
    if real:
        cfg.rewards["found_block"] = RewardTermCfg(func=found, weight=FOUND_BLOCK, params={"which": 0})
        cfg.rewards["found_top"] = RewardTermCfg(func=found, weight=FOUND_TOP, params={"which": 1})
    if in_a_row:
        best = sum(most for most, _, _ in points.values())
        cfg.rewards["another"] = RewardTermCfg(func=another, weight=best * ANOTHER_SECONDS)
        cfg.events["next_block"] = EventTermCfg(func=next_block, mode="step", params=dict(hand))
        cfg.metrics["already_stacked"] = MetricsTermCfg(func=already_stacked)
        cfg.episode_length_s = 12.0
    return cfg


def stack_rl_cfg():
    cfg = carry_rl_cfg()
    cfg.experiment_name = "stack"
    cfg.actor.hidden_dims = cfg.critic.hidden_dims = (512, 256, 128)
    cfg.actor.distribution_cfg["init_std"] = 0.7
    cfg.algorithm.entropy_coef = 0.0  # no pay for random moves. Placing needs a steady hand.
    cfg.algorithm.desired_kl = 0.02  # how much the brain may change per round. Twice the usual, to learn faster.
    return cfg


register_mjlab_task(task_id="Mjsims-Stack", env_cfg=stack_env_cfg(), play_env_cfg=stack_env_cfg(play=True, in_a_row=True),
                    rl_cfg=stack_rl_cfg())
