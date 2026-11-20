"""R48 (experiments/GO2/20261120_r48_tcu_scratch_and_clip, D-113/D-114): one-knob arms on the TCU baseline.

TCU = UnitreeGo2R47TCUEnvCfg + the R46 BS CLI overrides (+ NOTERM for TCU itself). CLI-only arms (CL, TN, SC, SN, STN) need no class.
Classes here:
  OP   TCU + the four official penalty terms, deep-copied from UnitreeGo2FlatEnvCfg (function, params, weight)
  PG   TCU with every reward term multiplied by the official posture gate clamp(-g_z, 0, .7)/.7,
       except upward, action_rate_l2, joint_acc_l2, joint_pos_limits (official leaves them ungated) and
       feet_gait (GaitReward already carries the gate)
  DC   TCU with the IdealPD actuator replaced by DCMotor, same gains/limits/armature/friction,
       saturation_effort = per-joint effort limit, actuator_velocity_limit 30 rad/s (official value)
  SCT  TCU + curriculum: base-contact termination and is_terminated stay on until env step 60 000 (iteration 2500), then off
  SAR  TCU + curriculum: action_rate_l2 -0.01 until env step 24 000 (iteration 1000), then -0.1
"""
import copy
import math

import torch

import isaaclab.envs.mdp as il_mdp
from isaaclab.actuators import DCMotorCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.mdp import gait_quality as gq
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import mjlab_style as mj

from .flat_env_cfg import UnitreeGo2FlatEnvCfg
from .r47_env_cfg import UnitreeGo2R47TCUEnvCfg

OFFICIAL_PENALTIES = ("joint_torques_l2", "joint_power", "contact_forces", "undesired_contacts")
PG_UNGATED = ("upward", "action_rate_l2", "joint_acc_l2", "joint_pos_limits", "feet_gait")


# ---------------------------------------------------------------- PG: official posture gate
def posture_gate(env) -> torch.Tensor:
    """Official robot_lab gate: 1 upright, fades from g_z = -.7 (~45 deg) to 0 at g_z = 0 (90 deg), 0 when inverted."""
    return torch.clamp(-env.scene["robot"].data.projected_gravity_b.torch[:, 2], 0, 0.7) / 0.7


def gated_ang_vel_xy_l2(env, asset_cfg=SceneEntityCfg("robot")):
    return il_mdp.ang_vel_xy_l2(env, asset_cfg) * posture_gate(env)


def gated_flat_orientation_l2(env, asset_cfg=SceneEntityCfg("robot")):
    return il_mdp.flat_orientation_l2(env, asset_cfg) * posture_gate(env)


def gated_track_linear(env, command_name, variance=0.25):
    return mj.track_linear(env, command_name, variance) * posture_gate(env)


def gated_track_angular(env, command_name, variance=0.5):
    return mj.track_angular(env, command_name, variance) * posture_gate(env)


def gated_posture(env, command_name, asset_cfg):
    return mj.posture(env, command_name, asset_cfg) * posture_gate(env)


def gated_stand_still(env, command_name, asset_cfg):
    return mj.stand_still(env, command_name, asset_cfg) * posture_gate(env)


def gated_clearance(env, command_name, asset_cfg, target_height=0.10):
    return mj.clearance(env, command_name, asset_cfg, target_height) * posture_gate(env)


def gated_slip(env, command_name, asset_cfg, sensor_cfg):
    return mj.slip(env, command_name, asset_cfg, sensor_cfg) * posture_gate(env)


def gated_soft_landing(env, command_name, sensor_cfg):
    return mj.soft_landing(env, command_name, sensor_cfg) * posture_gate(env)


def gated_angular_momentum(env):
    return mj.angular_momentum(env) * posture_gate(env)


class GatedSwingPeakTouchdownBonus(gq.SwingPeakTouchdownBonus):
    def __call__(self, env, command_name, asset_cfg, sensor_cfg, target_lift=0.05, min_air_time=0.2, peaked=False):
        return super().__call__(env, command_name, asset_cfg, sensor_cfg, target_lift, min_air_time, peaked) * posture_gate(env)


PG_WRAPPERS = {
    il_mdp.ang_vel_xy_l2: gated_ang_vel_xy_l2,
    il_mdp.flat_orientation_l2: gated_flat_orientation_l2,
    mj.track_linear: gated_track_linear,
    mj.track_angular: gated_track_angular,
    mj.posture: gated_posture,
    mj.stand_still: gated_stand_still,
    mj.clearance: gated_clearance,
    mj.slip: gated_slip,
    mj.soft_landing: gated_soft_landing,
    mj.angular_momentum: gated_angular_momentum,
    gq.SwingPeakTouchdownBonus: GatedSwingPeakTouchdownBonus,
}


# ---------------------------------------------------------------- SCT: termination curriculum
def contact_termination_until(env, env_ids, num_steps):
    """Base-contact termination and is_terminated on until `num_steps` env steps, then off (threshold inf, weight 0).
    Returns 1 while on, 0 after the switch (logged as Curriculum/...)."""
    if env.common_step_counter > num_steps:
        t = env.termination_manager.get_term_cfg("illegal_contact")
        if t.params["threshold"] != math.inf:
            t.params["threshold"] = math.inf
            env.termination_manager.set_term_cfg("illegal_contact", t)
            r = env.reward_manager.get_term_cfg("is_terminated")
            r.weight = 0.0
            env.reward_manager.set_term_cfg("is_terminated", r)
        return 0.0
    return 1.0


@configclass
class UnitreeGo2R48OPEnvCfg(UnitreeGo2R47TCUEnvCfg):
    """OP: TCU + official joint_torques_l2, joint_power, contact_forces, undesired_contacts."""

    def __post_init__(self):
        super().__post_init__()
        official = UnitreeGo2FlatEnvCfg()
        for name in OFFICIAL_PENALTIES:
            assert getattr(self.rewards, name) is None, name
            setattr(self.rewards, name, copy.deepcopy(getattr(official.rewards, name)))
            assert getattr(self.rewards, name).weight != 0.0, name


@configclass
class UnitreeGo2R48PGEnvCfg(UnitreeGo2R47TCUEnvCfg):
    """PG: TCU with the official posture gate on every term except PG_UNGATED (and is_terminated, which TCU removes)."""

    def __post_init__(self):
        super().__post_init__()
        for name, term in self.rewards.__dict__.items():
            if term is None or name in PG_UNGATED or name == "is_terminated":
                continue
            assert term.func in PG_WRAPPERS, f"PG: no gated wrapper for {name} ({term.func})"
            term.func = PG_WRAPPERS[term.func]


@configclass
class UnitreeGo2R48DCEnvCfg(UnitreeGo2R47TCUEnvCfg):
    """DC: TCU's actuator as DCMotor (same gains and limits; saturation = effort limit; velocity limit 30 rad/s)."""

    def __post_init__(self):
        super().__post_init__()
        pd = self.scene.robot.actuators["legs"]
        fields = {k: copy.deepcopy(v) for k, v in pd.to_dict().items() if k != "class_type"}
        dc = DCMotorCfg(**fields)
        dc.saturation_effort = copy.deepcopy(pd.actuator_effort_limit)
        dc.actuator_velocity_limit = 30.0
        self.scene.robot.actuators["legs"] = dc


@configclass
class UnitreeGo2R48SCTEnvCfg(UnitreeGo2R47TCUEnvCfg):
    """SCT: TCU (run with the BS terminations, i.e. without NOTERM) + contact-termination curriculum (off after step 60 000)."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.contact_termination = CurrTerm(func=contact_termination_until, params={"num_steps": 60000})


@configclass
class UnitreeGo2R48SAREnvCfg(UnitreeGo2R47TCUEnvCfg):
    """SAR: TCU + action_rate_l2 -0.01 until step 24 000, then -0.1."""

    def __post_init__(self):
        super().__post_init__()
        assert self.rewards.action_rate_l2.weight == -0.05
        self.rewards.action_rate_l2.weight = -0.01
        self.curriculum.action_rate = CurrTerm(
            func=il_mdp.modify_reward_weight, params={"term_name": "action_rate_l2", "weight": -0.1, "num_steps": 24000}
        )
