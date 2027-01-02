"""The carry task: everything in the lift task, plus a stack of blocks and points for bringing the block above it."""

from functools import cache

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.registry import register_mjlab_task

from mjsims.follow import BLOCK_HALF, GRIP_OPEN, JOINTS
from mjsims.lift_env import height, held, lift_env_cfg, lift_rl_cfg
from mjsims.reach_env import (BLOCK_FAR, BLOCK_NEAR, BLOCK_SIDE, HAND, TURN_AXIS_X, _hand_and_block, arm_spec,
                              block_spec, place_arm_anyhow)
from mjsims.reach_score import GRASP_CENTRE

TALLEST = 3  # blocks. Each attempt's stack is 1 to this many.
STACK_NAMES = [f"stack{n + 1}" for n in range(TALLEST)]  # bottom to top
STACK_NEAR, STACK_FAR = 0.14, 0.24  # metres from the arm's turning axis, where it can place on all these heights
STACK_GAP = 0.10  # metres between the stack and the loose block, so the open jaws fit
BESIDE_GAP = 0.045  # metres between them when the block starts right beside the stack, as if it was dropped there
CROOKED_SHIFT, CROOKED_TURN = 0.005, np.radians(10)  # how far off each block may sit from the one above it
PLACING_GAP = 0.0001  # metres under each placed block; blocks placed exactly touching break the GPU physics in 1% of starts
ARM_ROOM = 0.08  # metres between the stack and the arm's line to the block, when the hand starts at the block
START_ABOVE_STACK = 2 * BLOCK_HALF * TALLEST + 0.02  # metres, so the arm doesn't start touching the stack
UNUSED_X = -0.6  # metres, where stack blocks that aren't needed wait, out of reach

# Some attempts start as if the arm has just let go: open jaws around the stack's top block, or a little above it
JUST_LET_GO = 0.25  # share of attempts
LET_GO_ABOVE = 0.06  # metres
LET_GO_LEAN = 40.0  # degrees the fingers may lean from straight down
LET_GO_POSES = 2048

# The volume above the stack that the block should enter, measured at the block's centre
ZONE_SIDE = 0.01  # metres either way from the stack's centre
ZONE_TALL = 0.03  # metres up from where the block would rest
CARRY_FAR = 0.60  # metres from the volume where the carry points run out. Nothing starts further away.
FINISH_FAR = 0.10  # metres from the volume where the bonus for getting inside starts to grow
STANDING = 0.01  # metres the top block may sink before the stack counts as fallen

EPISODE_SECONDS = 6.0


# --- How each attempt starts ---


@cache
def let_go_starts(tallest=TALLEST):
    """Poses with the open jaws over a stack, and the stack that fits under each one.

    Returns joint angles in JOINTS order, then the top block's x, y and turn, and the number of blocks.
    It picks a pose first and puts the stack under the hand, which needs no solving for joint angles.
    """
    random, found = np.random.default_rng(1), []
    for blocks in range(1, tallest + 1):
        spec = arm_spec()
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1])
        stack = spec.worldbody.add_body(name="stack", mocap=True)
        # A millimetre wider than the real one, to leave some room
        stack.add_geom(name="stack", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[BLOCK_HALF + 0.001, BLOCK_HALF + 0.001, BLOCK_HALF * blocks])
        model = spec.compile()
        data = mujoco.MjData(model)
        where = [model.joint(name).qposadr[0] for name in JOINTS]
        low, high = np.array([model.joint(name).range for name in JOINTS]).T
        data.qpos[model.joint("gripper").qposadr[0]] = GRIP_OPEN
        hand = model.site("gripperframe").id
        top = BLOCK_HALF * (2 * blocks - 1)
        count = 0
        while count < LET_GO_POSES // tallest:
            angles = random.uniform(low, high)
            # These three joints add up to the hand's tip, so choose the last one to point the fingers down
            angles[3] = np.radians(90 + random.uniform(-LET_GO_LEAN, LET_GO_LEAN)) - angles[1] - angles[2]
            if not low[3] <= angles[3] <= high[3]:
                continue
            data.qpos[where] = angles
            mujoco.mj_kinematics(model, data)
            turn = data.site_xmat[hand].reshape(3, 3)
            x, y, z = data.site_xpos[hand] + turn @ GRASP_CENTRE
            out, side = np.hypot(x - TURN_AXIS_X, y), np.arctan2(y, x - TURN_AXIS_X)
            if not (STACK_NEAR <= out <= STACK_FAR and abs(side) <= BLOCK_SIDE and 0 <= z - top <= LET_GO_ABOVE):
                continue
            face = np.arctan2(turn[1, 2], turn[0, 2])  # turn the stack to face the jaws
            data.mocap_pos[0] = [x, y, BLOCK_HALF * blocks]
            data.mocap_quat[0] = [np.cos(face / 2), 0, 0, np.sin(face / 2)]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_collision(model, data)
            if data.ncon == 0:
                found.append([*angles, x, y, face, blocks])
                count += 1
    return np.array(found)


def stack_blocks(env):
    """How many blocks each attempt's stack has."""
    if not hasattr(env, "_stack_blocks"):  # asked for once before the first attempt is set up
        env._stack_blocks = torch.ones(env.num_envs, dtype=torch.long, device=env.device)
    return env._stack_blocks


def _random_spots(env, count, near, far):
    """Random places on the table around the arm, spread evenly over the area. Shape (count..., 2)."""
    distance = (near**2 + torch.rand(count, device=env.device) * (far**2 - near**2)).sqrt()
    side = (2 * torch.rand(count, device=env.device) - 1) * BLOCK_SIDE
    return torch.stack([TURN_AXIS_X + distance * side.cos(), distance * side.sin()], dim=-1)


def _either_way(env, shape, most):
    return (2 * torch.rand(shape, device=env.device) - 1) * most


def _put_down(env, env_ids, name, place, turn, level):
    """Put a block on the table, or `level` blocks up, without any speed."""
    state = torch.zeros(len(env_ids), 13, device=env.device)
    state[:, :2] = place
    state[:, 2] = BLOCK_HALF * (1 + 2 * level) + PLACING_GAP * (1 + level)
    state[:, :3] += env.scene.env_origins[env_ids]
    state[:, 3], state[:, 6] = (turn / 2).cos(), (turn / 2).sin()
    env.scene[name].write_root_state_to_sim(state, env_ids=env_ids)


def place_everything(env, env_ids, just_placed=0.0, around_block=0.0, tall=0.0, beside=0.0):
    """Pose the arm, build a slightly crooked stack of random height, and put the loose block somewhere clear of it.

    just_placed: share of attempts where the loose block starts on top of the stack, inside the open jaws.
    around_block: share where the open jaws start around or just above the loose block on the table.
    tall: share that get the tallest stack, on top of the usual even mix of heights.
    beside: share of the rest where the loose block lies right beside the stack.
    Returns which ones start with the block on the stack.
    """
    n = len(env_ids)
    place_arm_anyhow(env, env_ids, clearance=START_ABOVE_STACK)
    blocks = torch.randint(1, TALLEST + 1, (n,), device=env.device)
    blocks[torch.rand(n, device=env.device) < tall] = TALLEST
    place = _random_spots(env, (n,), STACK_NEAR, STACK_FAR)
    turn = _either_way(env, (n,), torch.pi / 4)

    chance = torch.rand(n, device=env.device)
    let_go, placed = chance < JUST_LET_GO + just_placed, chance < just_placed
    around = chance > 1 - around_block
    starts = torch.tensor(let_go_starts(TALLEST + (just_placed > 0)), device=env.device, dtype=torch.float)
    # The loose block needs one under it, and a stack has at most TALLEST, so they use different heights
    start = starts[starts[:, 8] <= TALLEST]
    start = start[torch.randint(len(start), (n,), device=env.device)]
    if just_placed > 0:
        on_top = starts[starts[:, 8] > 1]
        start[placed] = on_top[torch.randint(len(on_top), (n,), device=env.device)][placed]
    alone = starts[starts[:, 8] == 1]  # a stack of one is just a block on the table
    start[around] = alone[torch.randint(len(alone), (n,), device=env.device)][around]
    place[let_go], turn[let_go], blocks[let_go] = start[let_go, 5:7], start[let_go, 7], start[let_go, 8].long()
    blocks[placed] -= 1  # the top one is the loose block
    robot = env.scene["robot"]
    angles = robot.data.joint_pos[env_ids].clone()
    joints = robot.find_joints(JOINTS, preserve_order=True)[0]
    angles[:, joints] = torch.where((let_go | around)[:, None], start[:, :5], angles[:, joints])
    robot.write_joint_state_to_sim(angles, torch.zeros_like(angles), env_ids=env_ids)

    stack_blocks(env)[env_ids] = blocks

    if around_block > 0:
        # Keep the stack away from the block and from the arm reaching over to it
        tries = _random_spots(env, (n, 64), STACK_NEAR, STACK_FAR)
        reach = start[:, None, 5:7] - torch.tensor([TURN_AXIS_X, 0], device=env.device)
        out = tries - torch.tensor([TURN_AXIS_X, 0], device=env.device)
        along = ((out * reach).sum(dim=2) / reach.square().sum(dim=2)).clamp(0, 1)
        clear = ((out - along[..., None] * reach).norm(dim=2) > ARM_ROOM) & ((out - reach).norm(dim=2) > STACK_GAP)
        place[around] = tries[torch.arange(n, device=env.device), clear.int().argmax(dim=1)][around]

    # Build from the top down, so the top block stays where it was asked for
    at, facing = place.clone(), turn.clone()
    for level in reversed(range(TALLEST)):
        used = level < blocks
        unused = torch.tensor([UNUSED_X, 0.1 * level], device=env.device).expand(n, 2)
        _put_down(env, env_ids, STACK_NAMES[level], torch.where(used[:, None], at, unused), facing, level * used)
        at = torch.where(used[:, None], at + _either_way(env, (n, 2), CROOKED_SHIFT), at)
        facing = torch.where(used, facing + _either_way(env, (n,), CROOKED_TURN), facing)

    # Try 32 places for the loose block and take the first that is clear of the stack
    tries = _random_spots(env, (n, 32), BLOCK_NEAR, BLOCK_FAR)
    clear = (tries - place[:, None]).norm(dim=2) > STACK_GAP
    if beside > 0:
        close = torch.rand(n, device=env.device) < beside
        way = _either_way(env, (n, 32), torch.pi)
        gap = BESIDE_GAP + torch.rand((n, 32), device=env.device) * (STACK_GAP - BESIDE_GAP)
        by_stack = place[:, None] + gap[..., None] * torch.stack([way.cos(), way.sin()], dim=-1)
        out = by_stack - torch.tensor([TURN_AXIS_X, 0], device=env.device)
        distance, side = out.norm(dim=2), torch.atan2(out[..., 1], out[..., 0]).abs()
        in_reach = (distance > BLOCK_NEAR) & (distance < BLOCK_FAR) & (side < BLOCK_SIDE)
        tries[close], clear[close] = by_stack[close], in_reach[close]
    spots, turns = tries[torch.arange(n, device=env.device), clear.int().argmax(dim=1)], _either_way(env, (n,), torch.pi / 4)
    spots, turns = torch.where(around[:, None], start[:, 5:7], spots), torch.where(around, start[:, 7], turns)
    on_stack = place + _either_way(env, (n, 2), CROOKED_SHIFT)
    _put_down(env, env_ids, "block", torch.where(placed[:, None], on_stack, spots), torch.where(placed, turn, turns),
              blocks * placed)
    return placed


# --- Where the block should go ---


def stack_top(env):
    """Where the stack's top block is."""
    places = torch.stack([env.scene[name].data.root_link_pos_w for name in STACK_NAMES], dim=1)
    return places[torch.arange(env.num_envs, device=env.device), stack_blocks(env) - 1]


def spot(env):
    """Where the block's centre would be if it rested on top of the stack. Moves if the stack is bumped."""
    return stack_top(env) + torch.tensor([0, 0, 2 * BLOCK_HALF], device=env.device)


def spot_from_hand(env, asset_cfg):
    """Where that spot is, as the hand sees it, measured like the block's position."""
    hand_pos, hand_rot, _, _ = _hand_and_block(env, asset_cfg)
    return torch.einsum("nij,ni->nj", hand_rot, spot(env) - hand_pos) - torch.tensor(
        GRASP_CENTRE, device=env.device, dtype=torch.float)


def standing(env):
    """Is the stack still standing?"""
    top = stack_top(env)[:, 2] - env.scene.env_origins[:, 2]
    return top > BLOCK_HALF * (2 * stack_blocks(env) - 1) - STANDING


def distance_to_zone(env):
    """Metres from the block's centre to the nearest point of the volume above the stack. Zero inside it."""
    away = env.scene["block"].data.root_link_pos_w - spot(env)
    side = (away[:, :2].abs() - ZONE_SIDE).clamp(min=0)
    # A few millimetres below the resting height still counts, as the block can't be held exactly there
    up = torch.maximum(away[:, 2] - ZONE_TALL, -0.003 - away[:, 2]).clamp(min=0)
    return torch.cat([side, up[:, None]], dim=1).norm(dim=1)


def lift_to_stack(env, asset_cfg=HAND):
    """Like the lift task's points, but full at the height where the block would rest on this stack."""
    return (height(env) / (2 * BLOCK_HALF * stack_blocks(env))).clamp(0, 1) * held(env, asset_cfg)


def carry(env, asset_cfg=HAND):
    """A straight line: full with the block held in the volume, less the further away it is."""
    return (1 - distance_to_zone(env) / CARRY_FAR).clamp(min=0) * held(env, asset_cfg) * standing(env)


def finish(env, asset_cfg=HAND):
    """The bonus for being in the volume. It grows over the last stretch, so parking nearby isn't worth it."""
    return (1 - distance_to_zone(env) / FINISH_FAR).clamp(min=0) * held(env, asset_cfg) * standing(env)


# --- Putting it together ---


def stack_block_spec():
    spec = block_spec()
    spec.geom("block").rgba = [0.7, 0.3, 0.9, 1.0]
    return spec


def carry_env_cfg(play=False):
    cfg = lift_env_cfg(play)
    for level, name in enumerate(STACK_NAMES):
        cfg.scene.entities[name] = EntityCfg(
            spec_fn=stack_block_spec, init_state=EntityCfg.InitialStateCfg(pos=(0.2, 0, BLOCK_HALF * (1 + 2 * level))))
    for group in cfg.observations.values():
        # Added last, so a brain from the lift task can be given these inputs and keep the rest
        group.terms["spot_position"] = ObservationTermCfg(func=spot_from_hand, params={"asset_cfg": HAND})
    del cfg.events["pose_arm"], cfg.events["place_block"]
    cfg.events["place_everything"] = EventTermCfg(func=place_everything, mode="reset")
    cfg.rewards["lift"] = RewardTermCfg(func=lift_to_stack, weight=2.0, params={"asset_cfg": HAND})
    cfg.rewards["carry"] = RewardTermCfg(func=carry, weight=2.0, params={"asset_cfg": HAND})
    cfg.rewards["finish"] = RewardTermCfg(func=finish, weight=3.0, params={"asset_cfg": HAND})
    # Safety net: restart an attempt whose physics turned into nonsense, before it reaches the brain
    cfg.terminations["broken_physics"] = TerminationTermCfg(func=mdp.nan_detection)
    cfg.episode_length_s = EPISODE_SECONDS
    cfg.sim.nconmax, cfg.sim.njmax = 80, 500
    cfg.sim.mujoco.jacobian = "sparse"  # same physics, a quarter faster with this many blocks
    # Despite its name, this flag turns on MJWarp's exact box-on-box contacts. The default gives every contact
    # point the same depth, or finds only one point, and crooked stacks topple by themselves.
    cfg.sim.mujoco.disableflags = (*cfg.sim.mujoco.disableflags, "nativeccd")
    return cfg


def carry_rl_cfg():
    cfg = lift_rl_cfg()
    cfg.experiment_name = "carry"
    cfg.algorithm.entropy_coef = 0.001  # pay for random moves. At 0.005 they kept growing and shook the block out of the volume.
    return cfg


register_mjlab_task(task_id="Mjsims-Carry", env_cfg=carry_env_cfg(), play_env_cfg=carry_env_cfg(play=True),
                    rl_cfg=carry_rl_cfg())
