"""The reach task for mjlab: get the open jaws around a block, with thousands of arms at once.

Every function here works on all the arms together, so each tensor's first dimension is the arm.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat
from mjlab.viewer import ViewerConfig

from mjsims.follow import BLOCK_HALF, GRIP_CLOSED, GRIP_OPEN, HOME, JOINTS, MAX_JOINT_SPEED
from mjsims.reach_score import _SAMPLES, FAR, GRASP_CENTRE, GRASP_HALF, JAWS_OPEN, draw_grasp_space

ARM_XML = Path(__file__).parents[2] / "models/robotstudio_so101/so101.xml"

PHYSICS_STEP = 0.005  # seconds
STEPS_PER_ACTION = 4  # so the arm decides 50 times a second
EPISODE_SECONDS = 4.0

# The downloaded arm model's servos push at full force when only 0.17 degrees off target. On the real
# STS3215, push (as a fraction of full) = gain * 0.166 * error in radians, so about 20 degrees.
# 0.166 was measured by github.com/Rhoban/bam; 16 is the gain LeRobot sets on the SO101.
SERVO_GAIN = 16
FULL_FORCE = 2.94  # newton metres, 30 kg cm on the datasheet, same as the arm model
SERVO_STIFFNESS = SERVO_GAIN * 0.166 * FULL_FORCE  # newton metres per radian

MOST_LATE = 8  # physics steps a command can be held up, for reality.py

# Pressing on the table costs 1 point for every 20 newtons, up to 2 points. A light touch is nearly free.
PRESS_PER_POINT, PRESS_MOST = 20.0, 2.0

# Where blocks can start: anywhere the open jaws can get fully round them.
TURN_AXIS_X = 0.0388  # metres, the vertical axis the whole arm turns about
BLOCK_NEAR, BLOCK_FAR = 0.10, 0.30  # metres from that axis
BLOCK_SIDE = np.radians(105)  # how far round to each side

# How the arm can start: any joint angles that keep it this far above the table, clear of any block.
START_CLEARANCE = 0.05  # metres
START_POSES = 8192  # different poses to pick from


# --- The scene ---


def arm_spec():
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    for servo in spec.actuators:
        # No extra damping here: the joints' own damping already gives the servo's real top speed.
        servo.set_to_position(kp=SERVO_STIFFNESS, kv=0.0)
    draw_grasp_space(spec)
    return spec


def block_spec():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="block")
    body.add_freejoint(name="block")
    body.add_geom(name="block", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_HALF] * 3, mass=0.02,
                  rgba=[0.2, 0.4, 1.0, 1.0])
    return spec


# --- What it controls ---


@dataclass(kw_only=True)
class JointNudgeCfg(ActionTermCfg):
    """Each action turns the commanded angle of each arm joint a little. The jaws are held open, or get an action too."""

    moves_jaws: bool = False

    def build(self, env):
        return JointNudge(self, env)


class JointNudge(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.joints = self._entity.find_joints(JOINTS, preserve_order=True)[0]
        self.jaw = self._entity.find_joints("gripper")[0]
        limits = self._entity.data.soft_joint_pos_limits[:, self.joints]
        self.low, self.high = limits[..., 0], limits[..., 1]
        self.biggest = MAX_JOINT_SPEED * env.step_dt  # radians per action
        self.actions = torch.zeros(self.num_envs, len(JOINTS) + cfg.moves_jaws, device=self.device)
        self.command = self._entity.data.default_joint_pos[:, self.joints].clone()
        self.jaw_command = torch.full((self.num_envs, 1), GRIP_OPEN, device=self.device)
        self.wasted = torch.zeros_like(self.actions)  # the part of each action the joint couldn't follow
        self.earlier = torch.zeros(self.num_envs, 2, self.action_dim, device=self.device)  # the two actions before the last
        # A real arm is late and has slack in its gears. Both are zero unless reality.py sets them.
        self.late = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # physics steps
        self.slack = torch.zeros(self.num_envs, len(JOINTS) + 1, device=self.device)  # radians each way
        # Real servos also have a limit on how hard they push, and give up after pushing too hard for a while. All of it is
        # measured in radians between the command and the joint, since that's what sets how hard a servo pushes.
        none = torch.full((len(JOINTS) + 1,), torch.inf, device=self.device)
        self.most, self.tires_at, self.tired, self.tires_after = none, none.clone(), none.clone(), torch.inf
        self.strained = torch.zeros_like(self.slack)  # seconds each servo has been pushing too hard
        self.sent = torch.zeros(MOST_LATE + 1, self.num_envs, len(JOINTS) + 1, device=self.device)  # newest first

    @property
    def action_dim(self):
        return self.actions.shape[1]

    @property
    def raw_action(self):
        return self.actions

    def process_actions(self, actions):
        self.earlier = torch.stack([self.actions, self.earlier[:, 0]], dim=1)
        self.actions[:] = actions
        nudges = actions.clamp(-1, 1) * self.biggest
        before = self.commands().clone()
        self.command[:] = torch.clamp(self.command + nudges[:, :len(JOINTS)], self.low, self.high)
        if self.cfg.moves_jaws:
            self.jaw_command[:] = (self.jaw_command + nudges[:, len(JOINTS):]).clamp(GRIP_CLOSED, GRIP_OPEN)
        self.wasted[:] = actions - (self.commands() - before) / self.biggest

    def commands(self):
        """The angles the joints are told to go to, in action order."""
        return torch.cat([self.command, self.jaw_command], dim=1)[:, :self.action_dim]

    def apply_actions(self):
        self.sent = torch.cat([torch.cat([self.command, self.jaw_command], dim=1)[None], self.sent[:-1]])
        arrived = self.sent[self.late, torch.arange(self.num_envs, device=self.device)]
        angles = self._entity.data.joint_pos[:, self.joints + self.jaw]
        gap = arrived - angles  # inside the slack, turning the motor doesn't move the joint
        push = gap.sign() * (gap.abs() - self.slack).clamp(min=0)
        self.strained = torch.where(push.abs() > self.tires_at, self.strained + self._env.physics_dt, 0)
        most = torch.where(self.strained > self.tires_after, self.tired, self.most)
        self._entity.set_joint_position_target(angles + push.clamp(-most, most), joint_ids=self.joints + self.jaw)

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self.actions[env_ids] = self.wasted[env_ids] = 0.0
        self.command[env_ids] = self._entity.data.joint_pos[env_ids][:, self.joints]
        self.jaw_command[env_ids] = GRIP_OPEN
        given = getattr(self._env, "start_commands", None)  # attempts that pick up mid-job bring their own
        if given is not None:
            mine = given[env_ids]
            use = ~mine.isnan().any(dim=1)
            self.command[env_ids] = torch.where(use[:, None], mine[:, :-1], self.command[env_ids])
            self.jaw_command[env_ids] = torch.where(use[:, None], mine[:, -1:], self.jaw_command[env_ids])
        self.earlier[env_ids] = self.strained[env_ids] = 0.0
        self.sent[:, env_ids] = torch.cat([self.command, self.jaw_command], dim=1)[env_ids]


# --- How each attempt starts ---


@cache
def start_poses(clearance=START_CLEARANCE):
    """Random arm poses, in JOINTS order, that touch neither the arm itself nor a table raised by the clearance."""
    spec = arm_spec()
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1],
                            pos=[0, 0, clearance])
    model = spec.compile()
    data = mujoco.MjData(model)
    joints = [model.joint(name) for name in JOINTS]
    where = [joint.qposadr[0] for joint in joints]
    low, high = np.array([joint.range for joint in joints]).T
    data.qpos[model.joint("gripper").qposadr[0]] = GRIP_OPEN
    # These can't be raised above the clearance. The shoulder only turns on the spot, and the upper arm is
    # hinged about 0.1 m up, close to the middle.
    always_low = [model.body(name).id for name in (["shoulder", "upper_arm"] if clearance > 0.08 else ["shoulder"])]

    random, poses = np.random.default_rng(0), []
    while len(poses) < START_POSES:
        data.qpos[where] = random.uniform(low, high)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        bodies = model.geom_bodyid[data.contact.geom]
        if np.all(np.isin(bodies, always_low).any(axis=1) & (bodies == 0).any(axis=1)):
            poses.append(data.qpos[where].copy())
    return np.array(poses)


def place_arm_anyhow(env, env_ids, clearance=START_CLEARANCE):
    robot = env.scene["robot"]
    poses = torch.tensor(start_poses(clearance), device=env.device, dtype=torch.float)
    angles = robot.data.default_joint_pos[env_ids].clone()
    joints = robot.find_joints(JOINTS, preserve_order=True)[0]
    angles[:, joints] = poses[torch.randint(len(poses), (len(env_ids),), device=env.device)]
    robot.write_joint_state_to_sim(angles, torch.zeros_like(angles), env_ids=env_ids)


def place_block_anywhere(env, env_ids):
    chance = torch.rand(3, len(env_ids), device=env.device)
    # The square root spreads blocks evenly over the area. Without it they'd bunch up near the arm.
    distance = (BLOCK_NEAR**2 + chance[0] * (BLOCK_FAR**2 - BLOCK_NEAR**2)).sqrt()
    side = (2 * chance[1] - 1) * BLOCK_SIDE
    turn = (chance[2] - 0.5) * torch.pi / 2  # a cube looks the same every 90 degrees, so this is every way round
    state = torch.zeros(len(env_ids), 13, device=env.device)  # position, rotation, then no speed
    state[:, 0] = TURN_AXIS_X + distance * side.cos()
    state[:, 1] = distance * side.sin()
    state[:, 2] = BLOCK_HALF
    state[:, :3] += env.scene.env_origins[env_ids]
    state[:, 3], state[:, 6] = (turn / 2).cos(), (turn / 2).sin()
    env.scene["block"].write_root_state_to_sim(state, env_ids=env_ids)


# --- What it sees ---


def _hand_and_block(env, hand_cfg):
    """Position and rotation matrix of the hand and of the block."""
    hand, block = env.scene["robot"].data, env.scene["block"].data
    return (hand.site_pos_w[:, hand_cfg.site_ids].squeeze(1),
            matrix_from_quat(hand.site_quat_w[:, hand_cfg.site_ids].squeeze(1)),
            block.root_link_pos_w,
            matrix_from_quat(block.root_link_quat_w))


HAND = SceneEntityCfg("robot", site_names=("gripperframe",))


def block_from_hand(env, asset_cfg):
    """Where the block's centre is, measured from the middle of the jaw space, as the hand sees it."""
    hand_pos, hand_rot, block_pos, _ = _hand_and_block(env, asset_cfg)
    in_hand = torch.einsum("nij,ni->nj", hand_rot, block_pos - hand_pos)
    return in_hand - torch.tensor(GRASP_CENTRE, device=env.device, dtype=torch.float)


def block_rotation_from_hand(env, asset_cfg):
    """Which way the block is turned, as the hand sees it: two of its axes, six numbers."""
    _, hand_rot, _, block_rot = _hand_and_block(env, asset_cfg)
    return (hand_rot.transpose(1, 2) @ block_rot)[:, :, :2].flatten(1)


# --- What earns points. The same rule as reach_score.py, for many arms at once. ---
# Pressing on the table loses points. That part is only here, not in reach_score.py.


def _jaws_open(env):
    robot = env.scene["robot"]
    return robot.data.joint_pos[:, robot.find_joints("gripper")[0]].squeeze(1) >= JAWS_OPEN


def closeness(env, asset_cfg, any_jaws=False):
    distance = block_from_hand(env, asset_cfg).norm(dim=1)
    return (1 - distance / FAR).clamp(min=0) * (any_jaws | _jaws_open(env))


def inside(env, asset_cfg, any_jaws=False):
    _, hand_rot, _, block_rot = _hand_and_block(env, asset_cfg)
    samples = torch.tensor(_SAMPLES * BLOCK_HALF, device=env.device, dtype=torch.float)
    turn = hand_rot.transpose(1, 2) @ block_rot
    points = block_from_hand(env, asset_cfg)[:, None] + torch.einsum("nij,kj->nki", turn, samples)
    half = torch.tensor(GRASP_HALF, device=env.device, dtype=torch.float)
    return (points.abs() <= half).all(dim=2).float().mean(dim=1) * (any_jaws | _jaws_open(env))


TABLE_PUSH = ContactSensorCfg(
    name="table_push",
    primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),  # the whole arm
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="netforce",
    history_length=STEPS_PER_ACTION,  # so a quick hit between two decisions still counts
)


def table_push(env):
    """How hard the arm pushes down on the table, in newtons, averaged since the last decision."""
    return env.scene["table_push"].data.force_history[..., 2].abs().mean(dim=2).squeeze(1)


def pressing(env):
    return (table_push(env) / PRESS_PER_POINT).clamp(max=PRESS_MOST)


# --- Putting it together ---


def reach_env_cfg(play=False):
    sees = {
        "joint_angles": ObservationTermCfg(func=mdp.joint_pos_rel),
        "joint_speeds": ObservationTermCfg(func=mdp.joint_vel_rel),
        "block_position": ObservationTermCfg(func=block_from_hand, params={"asset_cfg": HAND}),
        "block_rotation": ObservationTermCfg(func=block_rotation_from_hand, params={"asset_cfg": HAND}),
        "last_action": ObservationTermCfg(func=mdp.last_action),
    }
    start_angles = dict(zip(JOINTS, HOME.tolist())) | {"gripper": GRIP_OPEN}
    robot = EntityCfg(
        spec_fn=arm_spec,
        init_state=EntityCfg.InitialStateCfg(joint_pos=start_angles),
        articulation=EntityArticulationInfoCfg(actuators=(XmlActuatorCfg(target_names_expr=(".*",)),)),
    )
    block = EntityCfg(spec_fn=block_spec, init_state=EntityCfg.InitialStateCfg(pos=(0, 0, BLOCK_HALF)))
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=9 if play else 4096,
                       env_spacing=1.0, entities={"robot": robot, "block": block}, sensors=(TABLE_PUSH,)),
        actions={"joints": JointNudgeCfg(entity_name="robot")},
        # The critic is a second network, used only in training, that guesses how well things will go.
        observations={"actor": ObservationGroupCfg(sees), "critic": ObservationGroupCfg(dict(sees))},
        rewards={
            "closeness": RewardTermCfg(func=closeness, weight=1.0, params={"asset_cfg": HAND}),
            "inside": RewardTermCfg(func=inside, weight=1.0, params={"asset_cfg": HAND}),
            "pressing": RewardTermCfg(func=pressing, weight=-1.0),
        },
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        events={
            "place_arm": EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset",
                                      params={"pose_range": {}, "velocity_range": {}}),
            "pose_arm": EventTermCfg(func=place_arm_anyhow, mode="reset"),
            "place_block": EventTermCfg(func=place_block_anywhere, mode="reset"),
        },
        sim=SimulationCfg(nconmax=50, njmax=300, mujoco=MujocoCfg(
            timestep=PHYSICS_STEP, iterations=10, ls_iterations=20, impratio=10, cone="elliptic")),
        decimation=STEPS_PER_ACTION,
        episode_length_s=EPISODE_SECONDS,
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot",
                            body_name="base", distance=1.2, elevation=-25.0, azimuth=130.0),
    )


def reach_rl_cfg():
    """Settings for PPO, the learning method. These follow mjlab's cube-lifting example."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(256, 128, 64), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(256, 128, 64), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005,
            num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
            gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0),
        experiment_name="reach",
        num_steps_per_env=24,
        max_iterations=500,
        save_interval=25,  # rounds between saved copies of the brain, for previews
        logger="tensorboard",  # keeps everything on this machine
        upload_model=False,
    )


register_mjlab_task(task_id="Mjsims-Reach", env_cfg=reach_env_cfg(), play_env_cfg=reach_env_cfg(play=True),
                    rl_cfg=reach_rl_cfg())
