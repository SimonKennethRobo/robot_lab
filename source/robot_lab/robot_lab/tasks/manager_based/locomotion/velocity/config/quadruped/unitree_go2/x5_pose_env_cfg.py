"""vel-pose-track v3: Go2 + ARX X5 body-pose locomotion = L1 recipe + the minimum the arm and pose need.

Base is R9 L1 (robot_lab_go2_r9_l1_m1_linvar0625_s42): mjlab-style rewards, IdealPD legs, no phase,
normalized observations, no action delay. Every change below is listed in the X1 PLAN; nothing else
from the vel-pose-v2 recipe (stage curricula, gait patches, hard resets, recovery) is carried over.
"""

import copy

from isaaclab.managers import EventTermCfg as Event
from isaaclab.managers import ObservationTermCfg as Obs
from isaaclab.managers import RewardTermCfg as Rew
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as Done
from isaaclab.envs import mdp as core
from isaaclab.utils import configclass

from robot_lab.assets.go2_x5 import (
    UNITREE_GO2_X5_CFG,
    X5_ACCELERATION_LIMIT,
    X5_JOINTS,
    X5_VELOCITY_LIMIT,
)
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import x5_pose as x5

from .r9_env_cfg import UnitreeGo2R9L1EnvCfg

GO2_BODIES = "^(?!x5_).*"


def apply_x5(cfg):
    """Go2-X5 additions (arm asset and generator, pose command, arm observations, pose rewards, arm/payload events, height-fall termination) applied to a Go2 env cfg.

    X13: extracted from UnitreeGo2X5PoseEnvCfg.__post_init__ (the resolved config of every existing X task is unchanged) so that the same step can be applied to other bases (Go2X5-PoseRC2).
    Reads cfg.x5_policy_arm_obs / cfg.x5_use_ik_reference when present (default True).
    """
    legs = cfg.joint_names
    leg_cfg = SceneEntityCfg("robot", joint_names=legs, preserve_order=True)
    arm_cfg = SceneEntityCfg("robot", joint_names=X5_JOINTS, preserve_order=True)

    # ---------------- robot: X5 asset, L1 leg PD and leg default pose ----------------
    l1_robot = cfg.scene.robot
    robot = UNITREE_GO2_X5_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    leg_actuator = copy.deepcopy(l1_robot.actuators["legs"])
    leg_actuator.joint_names_expr = [".*_(hip|thigh|calf)_joint"]
    arm_defaults = {k: v for k, v in robot.init_state.joint_pos.items() if k.startswith("x5_")}
    robot.init_state = robot.init_state.replace(
        pos=l1_robot.init_state.pos, joint_pos={**l1_robot.init_state.joint_pos, **arm_defaults}
    )
    robot.actuators = {"legs": leg_actuator, "arm": robot.actuators["arm"], "gripper": robot.actuators["gripper"]}
    cfg.scene.robot = robot

    # ---------------- commands: separate body-pose command ----------------
    cfg.commands.base_velocity.rel_standing_envs = 0.15  # posing in place is a primary use
    cfg.commands.base_pose = x5.BodyPoseCommandCfg()

    # ---------------- actions: 12 leg targets + exogenous arm generator ----------------
    old = cfg.actions.joint_pos
    cfg.actions.joint_pos = x5.ArmLegActionCfg(
        **{k: copy.deepcopy(getattr(old, k)) for k in old.to_dict() if k != "class_type"},
        arm_max_velocity=dict(X5_VELOCITY_LIMIT),
        arm_max_acceleration=dict(X5_ACCELERATION_LIMIT),
    )

    # ---------------- observations ----------------
    # L1's critic reads every joint; keep both groups on the 12 legs in L1's policy order
    # (FR, FL, RR, RL with preserve_order=True) so arm/gripper appear only in the arm terms.
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.joint_pos.params["asset_cfg"] = copy.deepcopy(leg_cfg)
        group.joint_vel.params["asset_cfg"] = copy.deepcopy(leg_cfg)
    pose_obs = Obs(func=core.generated_commands, params={"command_name": "base_pose"})
    arm_terms = {
        "arm_joint_pos": Obs(func=x5.arm_joint_pos, params={"asset_cfg": arm_cfg}),
        "arm_joint_vel": Obs(func=x5.arm_joint_vel, params={"asset_cfg": arm_cfg}),
        "arm_joint_target": Obs(func=x5.arm_joint_target, params={"asset_cfg": arm_cfg}),
    }
    cfg.observations.policy.pose_commands = pose_obs
    cfg.observations.critic.pose_commands = copy.deepcopy(pose_obs)
    for name, term in arm_terms.items():
        if getattr(cfg, "x5_policy_arm_obs", True):
            setattr(cfg.observations.policy, name, term)
        setattr(cfg.observations.critic, name, copy.deepcopy(term))
    cfg.observations.critic.ee_payload_mass = Obs(func=x5.ee_payload_mass)

    # ---------------- rewards ----------------
    r = cfg.rewards
    r.track_lin_vel_xy_exp.func = x5.track_linear_yaw  # L1 variance .0625 kept
    r.track_ang_vel_z_exp.func = x5.track_angular_world
    r.flat_orientation_l2 = None  # replaced by commanded-tilt tracking
    r.track_height = Rew(func=x5.track_height, weight=1.0, params={"std": 0.05})
    r.track_tilt = Rew(func=x5.track_tilt, weight=1.0, params={"std": 0.1})
    ik = getattr(cfg, "x5_use_ik_reference", True)
    r.mj_posture.func = x5.posture_ref
    r.mj_posture.params["use_ik"] = ik
    r.stand_still.func = x5.stand_still_ref
    r.stand_still.params["use_ik"] = ik
    r.mj_angular_momentum.func = x5.angular_momentum_subset
    r.mj_angular_momentum.params = {"asset_cfg": SceneEntityCfg("robot", body_names=GO2_BODIES)}
    r.joint_acc_l2.params["asset_cfg"] = copy.deepcopy(leg_cfg)
    r.joint_pos_limits.params["asset_cfg"] = copy.deepcopy(leg_cfg)

    # ---------------- events ----------------
    e = cfg.events
    e.randomize_rigid_body_mass_others.params["asset_cfg"] = SceneEntityCfg(
        "robot", body_names="^(?!.*base)(?!x5_).*"
    )
    e.randomize_actuator_gains.params["asset_cfg"] = copy.deepcopy(leg_cfg)
    e.randomize_arm_mass = Event(
        func=core.randomize_rigid_body_mass,
        mode="startup",
        params={
            # Massive links only: x5_camera(_support) have zero mass, and inertia rescaling would divide by it.
            "asset_cfg": SceneEntityCfg("robot", body_names="x5_(base_link|link[1-8])"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    e.ee_payload = Event(func=x5.add_ee_payload, mode="startup", params={"mass_range": (0.0, 2.0)})
    # D-030: measured mount is the nominal (URDF); +/-10 mm per axis around it.
    e.randomize_arm_mount = Event(
        func=x5.randomize_arm_mount, mode="startup", params={"offset_range": (0.01, 0.01, 0.01)}
    )

    # ---------------- terminations ----------------
    # Arm-base and arm-ground contact are disturbances, so base contact can no longer mean a fall.
    cfg.terminations.illegal_contact = None
    cfg.terminations.fell = Done(func=x5.fell)


@configclass
class UnitreeGo2X5PoseEnvCfg(UnitreeGo2R9L1EnvCfg):
    """X1a: IK-referenced posture and arm state/target in the actor."""

    x5_ramp_updates: int = 1000
    x5_pose_ramp_updates: int | None = None
    """X6: separate pose-command ramp (None = use x5_ramp_updates)."""
    """Arm speed and pose range rise linearly from 0 to full over this many PPO updates (0 = off)."""
    x5_steps_per_update: int = 24
    x5_arm_hold_until_updates: int = 0
    """X13 (default 0 = unchanged): the arm generator is held (intensity 0) until this many PPO updates, then its ramp (x5_ramp_updates) starts."""
    x5_ramp_start_updates: int = 0
    """X11: the ramp starts at this many PPO updates (0 = from zero; set to cap x ramp updates to resume at the cap)."""
    x5_use_ik_reference: bool = True
    x5_policy_arm_obs: bool = True

    def __post_init__(self):
        super().__post_init__()
        apply_x5(self)


@configclass
class UnitreeGo2X5PoseNoArmObsEnvCfg(UnitreeGo2X5PoseEnvCfg):
    """X1b: X1a without arm position/velocity/target in the actor (critic keeps them)."""

    x5_policy_arm_obs: bool = False


@configclass
class UnitreeGo2X5PoseDefaultRefEnvCfg(UnitreeGo2X5PoseEnvCfg):
    """X1c: X1a with L1's default-pose posture/stand_still reference instead of the IK reference."""

    x5_use_ik_reference: bool = False


# ---------------- X2 (D-028 campaign slot 3): fix the unlearned linear velocity tracking of X1 ----------------
# Base = X1a recipe + measured mount (D-030) + +/-10 mm mount randomization (UnitreeGo2X5PoseEnvCfg as of X2).


@configclass
class UnitreeGo2X5PoseX2aEnvCfg(UnitreeGo2X5PoseEnvCfg):
    """X2a: linear tracking variance .0625 -> .25 (M1 value; M1 walks from early training)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.params["variance"] = 0.25


@configclass
class UnitreeGo2X5PoseX2bEnvCfg(UnitreeGo2X5PoseEnvCfg):
    """X2b: keep variance .0625, linear tracking weight 1 -> 3."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.weight = 3.0


@configclass
class UnitreeGo2X5PoseX2cEnvCfg(UnitreeGo2X5PoseEnvCfg):
    """X2c: linear tracking variance .0625 -> .125 (dose point between X1a and X2a)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.params["variance"] = 0.125
