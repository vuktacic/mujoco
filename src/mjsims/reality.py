"""What a real arm adds to the simulation: everything arrives late, positions are seen slightly wrong, gears have slack,
and no two arms are equally strong or grippy. Each attempt (or each simulated arm) gets its own random amounts,
so the brain has to cope with all of them.

It also only knows where a block is from the camera on the wrist. What that hasn't seen yet, the brain has to go and find,
and what is out of view it remembers where it last was.

Only the brain's own inputs are spoiled: the points, and the second network that is used only in training, still see the
truth."""

import math

import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from mjsims.carry_env import STACK_NAMES, stack_blocks
from mjsims.follow import BLOCK_HALF, JOINTS
from mjsims.reach_env import BLOCK_SIDE, GRASP_CENTRE, MOST_LATE, SERVO_GAIN, TURN_AXIS_X, _hand_and_block
from mjsims.wrist_camera import blocks_seen, in_picture

# Delay, new for each attempt
COMMANDS_LATE = 6  # up to this many physics steps of 5 ms until a command reaches the servos, so 0 to 30 ms
SIGHT_LATE = 3  # up to this many decisions of 20 ms until a block's position reaches the brain, so 0 to 60 ms

# Errors in where the blocks seem to be, in metres for each direction (one standard deviation)
WRONG_TOGETHER = 0.002  # everything shifted the same way: a slightly misplaced camera. New for each attempt.
WRONG_APART = 0.0015  # the block and the stack each by their own amount. New for each block.
SHAKE = 0.001  # new for each decision
WRONG_TURN, SHAKE_TURN = np.radians(2), np.radians(1)  # the same for which way they're turned

ERRORS_GROW = 0.15  # metres from the camera where the errors above start to grow: twice as far away, twice as wrong

# The camera on the wrist
PICTURES = 30  # a second
GUESS = (0.20, 0.0, BLOCK_HALF)  # where a block it has never seen is assumed to be: the middle of the table in reach
LONG_AGO = 1.0  # seconds since it last saw a block, where "how long ago" is three quarters of the way to its most
SEARCH_SIDES, SEARCH_OUT = 7, (0.15, 0.26)  # the table is split into 7 directions and 2 distances, to remember where it looked
FORGET = 0.995  # each decision. Where it looked 3 s ago counts half.

BLOCKS = 1 + len(STACK_NAMES)

# The arm
SLACK = (np.radians(0.2), np.radians(0.45))  # gear slack each way. Datasheet: 0.5 degrees in all, measured: up to 0.87.
ANGLE_WRONG = np.radians(1)  # each joint's zero point can be this far off
FORCE = (0.8, 1.05)  # times the 12 V servo's force. Supplies sag under load.
DRAG = (0.8, 1.25)  # times the joints' own friction
JAW_GRIP = (0.5, 1.1)  # times the jaws' friction
WEIGHT = 0.35  # blocks weigh from half to twice 20 grams: e^(-2 x this) to e^(2 x this)

# Servos protecting themselves, as shares of full force. LeRobot sets the jaw's numbers on the SO101, the rest are defaults.
FULL_PUSH = 1 / (SERVO_GAIN * 0.166)  # radians off target where a servo pushes with full force
JAW_MOST = 0.5
TIRES_AT, JAW_TIRES_AT = 0.8, 0.25  # pushing harder than this...
TIRES_AFTER = 2.0  # ...for this many seconds...
TIRED = 0.2  # ...leaves this much, until it's asked to push less

# The blocks and the surroundings
SIZE = (0.98, 1.0)  # times 3 cm, for each side of each block. Only smaller, so stacks don't start out squeezed together.
BLOCK_GRIP = (0.7, 1.3)  # times the friction of the blocks on each other and on the table
CABLE = 0.3  # newtons each way at the hand, the same for a whole attempt: the camera's cable
BUMP, BUMP_LASTS, BUMP_EVERY = 1.0, (0.1, 0.3), (2.0, 6.0)  # newtons each way on the forearm, and seconds

# Training can start easy and ramp up to all of the delays and errors above. Thrown in at full strength, a brain would fail
# most of the time, and then not placing the block at all pays best.
RAMP = 0  # decisions until full strength. Zero is full strength from the start.
HIDE_RAMP = 0  # the same for searching: until then, some attempts are told where everything is at the start


def strength(env):
    return min(1.0, env.common_step_counter / RAMP) if RAMP else 1.0


def hidden(env):
    return min(1.0, env.common_step_counter / HIDE_RAMP) if HIDE_RAMP else 1.0


class Eyes:
    """What the brain knows about where the blocks are: what the wrist camera saw last, a little late and a little wrong.

    It remembers the loose block and each block of the stack. Nobody tells it how tall the stack is: the highest one it has
    seen counts as the top, so it's wrong about the height until it has seen the real top.
    """

    def __init__(self, env):
        n, device = env.num_envs, env.device
        self.past = torch.zeros(SIGHT_LATE + 1, n, BLOCKS, 7, device=device)  # newest first: place and turn of each block
        self.past_seen = torch.zeros(SIGHT_LATE + 1, n, BLOCKS, device=device)  # 0 for not seen, or else how wrong: 1 and up
        self.late = torch.zeros(n, dtype=torch.long, device=device)
        self.together, self.apart = torch.zeros(n, 1, 3, device=device), torch.zeros(n, BLOCKS, 3, device=device)
        self.turned = torch.zeros(n, BLOCKS, device=device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)  # blocks that just appeared have no past
        self.looked_at = -1

        # The memory, for the loose block and then the stack's blocks from the bottom up
        self.places = (env.scene.env_origins + torch.tensor(GUESS, device=device))[:, None].repeat(1, BLOCKS, 1)
        self.turns = torch.eye(3, device=device).repeat(n, BLOCKS, 1, 1)
        self.known = torch.zeros(n, BLOCKS, dtype=torch.bool, device=device)
        self.ago = torch.zeros(n, BLOCKS, device=device)  # seconds since it last saw them
        self.told = torch.zeros(n, dtype=torch.bool, device=device)  # gets to know all the places without looking
        self.found = torch.zeros(n, 2, device=device)  # has it just seen the loose block, and the real top, for the first time
        self.picture = torch.rand(n, device=device)  # how far along the next picture is
        sides, out = torch.linspace(-BLOCK_SIDE, BLOCK_SIDE, SEARCH_SIDES, device=device), torch.tensor(SEARCH_OUT, device=device)
        sides, out = (x.flatten() for x in torch.meshgrid(sides, out, indexing="ij"))
        self.table = torch.stack([TURN_AXIS_X + out * sides.cos(), out * sides.sin(), torch.full_like(out, BLOCK_HALF)], dim=1)
        self.searched = torch.zeros(n, len(self.table), device=device)

        model, self.mount = env.sim.mj_model, env.scene["robot"].find_bodies("camera_mount")[0][0]
        self.joints = [model.joint(f"robot/{name}").id for name in JOINTS]
        self.arm_joints = env.scene["robot"].find_joints(JOINTS, preserve_order=True)[0]
        camera = model.camera("robot/wrist_cam").id
        self.view = math.radians(model.cam_fovy[camera])
        self.camera_pos = torch.tensor(model.cam_pos[camera], device=device, dtype=torch.float)
        self.camera_rot = matrix_from_quat(torch.tensor(model.cam_quat[camera], device=device, dtype=torch.float)[None])[0]

    def forget(self, env, env_ids, which):
        self.places[env_ids, which] = env.scene.env_origins[env_ids] + torch.tensor(GUESS, device=env.device)
        self.turns[env_ids, which] = torch.eye(3, device=env.device)
        self.known[env_ids, which], self.ago[env_ids, which] = False, 0
        self.searched[env_ids] = 0

    def misjudge(self, env_ids, amount):
        """New errors for these arms' blocks."""
        self.apart[env_ids] = torch.randn(len(env_ids), BLOCKS, 3, device=self.apart.device) * WRONG_APART * amount
        self.turned[env_ids] = torch.randn(len(env_ids), BLOCKS, device=self.apart.device) * WRONG_TURN * amount
        self.fresh[env_ids] = True
        self.looked_at = -1

    def another(self, env, env_ids):
        """The block became the stack's top, so what it knew about the block now goes for the stack. The new block is unknown."""
        for memory in (self.places, self.turns, self.known, self.ago):
            memory[env_ids, stack_blocks(env)[env_ids]] = memory[env_ids, 0]
        self.forget(env, env_ids, 0)
        self.told[env_ids] = False
        self.misjudge(env_ids, strength(env))

    def _camera(self, env):
        robot = env.scene["robot"].data
        rot = matrix_from_quat(robot.body_link_quat_w[:, self.mount])
        return robot.body_link_pos_w[:, self.mount] + rot @ self.camera_pos, rot @ self.camera_rot

    def look(self, env):
        """Places (arms, 2, 3) and rotation matrices (arms, 2, 3, 3) of the block and of the stack's top, as it believes."""
        if self.looked_at != env.common_step_counter:
            self._update(env)
        arms, top = torch.arange(env.num_envs, device=env.device), self.top()
        places, turns = (torch.stack([known[:, 0], known[arms, top]], dim=1) for known in (self.places, self.turns))
        # Looking a place up goes through the joint angles again. If the arm hasn't moved, their errors cancel out.
        return places - self._misplaced(env, places), turns

    def _misplaced(self, env, places):
        """How far off a place seen from the hand ends up, because each joint angle is read slightly wrong."""
        axes, anchors = env.sim.data.xaxis[:, self.joints], env.sim.data.xanchor[:, self.joints]
        turned = axes * env.scene["robot"].data.encoder_bias[:, self.arm_joints, None]
        return torch.linalg.cross(turned[:, None], places[:, :, None] - anchors[:, None]).sum(dim=2)

    def top(self):
        """Which block it takes for the stack's top: the highest one it has seen, or the first if it hasn't seen any."""
        return torch.where(self.known[:, 1:], self.places[:, 1:, 2], -1).argmax(dim=1) + 1

    def _update(self, env):
        poses = torch.stack([torch.cat([env.scene[name].data.root_link_pos_w, env.scene[name].data.root_link_quat_w], dim=1)
                             for name in ("block", *STACK_NAMES)], dim=1)
        arms, top = torch.arange(env.num_envs, device=env.device), stack_blocks(env)
        there = torch.arange(BLOCKS, device=env.device) <= top[:, None]  # the others wait out of reach and don't count
        camera = self._camera(env)
        seen = there & blocks_seen(poses[:, :, :3], matrix_from_quat(poses[:, :, 3:].reshape(-1, 4)).unflatten(0, (-1, BLOCKS)),
                                   *camera, self.view)
        wrong = seen * ((poses[:, :, :3] - camera[0][:, None]).norm(dim=2) / ERRORS_GROW).clamp(min=1)
        self.past, self.past_seen = torch.cat([poses[None], self.past[:-1]]), torch.cat([wrong[None], self.past_seen[:-1]])
        self.past[:, self.fresh], self.past_seen[:, self.fresh] = poses[self.fresh], wrong[self.fresh]

        # Each new picture replaces what it remembered about the blocks in it
        self.picture += PICTURES * env.step_dt
        arrived, self.picture = self.picture >= 1, self.picture % 1
        told = self.fresh & self.told
        wrong = torch.where(told[:, None], there.float(), self.past_seen[self.late, arms])
        new = (wrong > 0) & (arrived | told)[:, None]
        first = new & ~self.known & ~told[:, None]
        self.found = torch.stack([first[:, 0], first[arms, top]], dim=1).float()
        self.known |= new
        self.ago = torch.where(new, 0, self.ago + env.step_dt)
        then = self.past[self.late, arms]
        places = then[:, :, :3] + wrong[:, :, None] * (
            self.together + self.apart + torch.randn_like(self.apart) * SHAKE * strength(env))
        places = places + self._misplaced(env, places)
        turn = self.turned + torch.randn_like(self.turned) * SHAKE_TURN * strength(env)
        cos, sin, no, one = turn.cos(), turn.sin(), torch.zeros_like(turn), torch.ones_like(turn)
        about_up = torch.stack([cos, -sin, no, sin, cos, no, no, no, one], dim=2).unflatten(2, (3, 3))
        turns = about_up @ matrix_from_quat(then[:, :, 3:].reshape(-1, 4)).unflatten(0, (-1, BLOCKS))
        self.places = torch.where(new[:, :, None], places, self.places)
        self.turns = torch.where(new[:, :, None, None], turns, self.turns)

        looked = in_picture(env.scene.env_origins[:, None] + self.table, *camera, self.view)
        self.searched = torch.where(looked, 1.0, self.searched * FORGET)
        self.fresh[:] = False
        self.looked_at = env.common_step_counter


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
    for block in range(BLOCKS):
        sight.forget(env, env_ids, block)
    # Attempts that start in the middle of the job would have seen everything by then
    sight.told[env_ids] = torch.isfinite(env._time_limit[env_ids]) | (torch.rand(n, device=device) >= hidden(env))
    term.late[env_ids] = (torch.rand(n, device=device) * (COMMANDS_LATE * amount + 1)).long()
    jaw = torch.arange(term.slack.shape[1], device=device) == term.slack.shape[1] - 1
    term.most = FULL_PUSH * torch.where(jaw, JAW_MOST, 1.0)
    term.tires_at = FULL_PUSH * torch.where(jaw, JAW_TIRES_AT, TIRES_AT)
    term.tired = torch.full_like(term.most, FULL_PUSH * TIRED)
    term.tires_after = TIRES_AFTER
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
    return torch.cat([torch.tanh(away / close_up), looks_resting(away, turns[:, 0])[:, None].float()], dim=1)


def memory(env, real):
    """Whether it has ever seen the block and any of the stack, how long ago, and where on the table it has looked."""
    if not real:  # it's told everything, all the time
        return torch.cat([torch.ones(env.num_envs, 2, device=env.device), torch.zeros(env.num_envs, 2, device=env.device),
                          torch.ones(env.num_envs, SEARCH_SIDES * len(SEARCH_OUT), device=env.device)], dim=1)
    sight = eyes(env)
    sight.look(env)
    which = torch.stack([torch.zeros_like(sight.top()), sight.top()], dim=1)
    known, ago = sight.known.gather(1, which), sight.ago.gather(1, which)
    return torch.cat([known.float(), torch.where(known, torch.tanh(ago / LONG_AGO), 1.0), sight.searched], dim=1)


def found(env, which):
    """Once, when the camera first sees the loose block (0) or the stack's real top (1)."""
    return eyes(env).found[:, which] / env.step_dt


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
    for name in ("block", *STACK_NAMES):
        block = {"asset_cfg": SceneEntityCfg(name, geom_names=(".*",)), "operation": "scale"}
        once[f"{name}_size"] = (dr.geom_size, block | {"ranges": SIZE})
        once[f"{name}_grip"] = (dr.geom_friction, block | {"ranges": BLOCK_GRIP})
    for name, (func, params) in once.items():
        cfg.events[name] = EventTermCfg(func=func, mode="startup", params=params)
    cfg.events["new_conditions"] = EventTermCfg(func=new_conditions, mode="reset")
    cfg.events["cable"] = EventTermCfg(func=mdp.apply_external_force_torque, mode="reset", params={
        "asset_cfg": robot(body_names=("gripper",)), "force_range": (-CABLE, CABLE), "torque_range": (0.0, 0.0)})
    cfg.events["bumps"] = EventTermCfg(func=mdp.apply_body_impulse, mode="step", params={
        "asset_cfg": robot(body_names=("lower_arm",)), "force_range": (-BUMP, BUMP), "torque_range": (0.0, 0.0),
        "duration_s": BUMP_LASTS, "cooldown_s": BUMP_EVERY})


assert COMMANDS_LATE <= MOST_LATE
