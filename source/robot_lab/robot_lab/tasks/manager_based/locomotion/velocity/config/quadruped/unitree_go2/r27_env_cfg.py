"""R27 (F-061, D-057): fall recovery and self-righting on R23B.

Simon (rl_sar MuJoCo, R25): the gait is good, but the robot does not catch itself when it is about to fall and
never gets up once on its side or back. R23B resets tilt only +-.5 rad and terminates on base contact, so the
policy never trains in post-contact or fallen states.
A: no base-contact termination (timeout and out-of-bounds only) + 20% of resets in a uniformly random
   orientation (SO(3)) dropped from default height + 0.1 m.
B: A + upright gating: while tilt > 60 deg the positive terms (tracking, gait, posture, swing bonus) pay 0 and an
   upright-recovery term pays (uprightness + standing height) / 2.
"""
import math

import torch
from isaaclab.envs import mdp as core
from isaaclab.managers import EventTermCfg as Event
from isaaclab.managers import RewardTermCfg as Rew
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.mdp import gait_quality, mjlab_style, rewards as rl_rewards

from .r23_env_cfg import UnitreeGo2R23BEnvCfg

FALLEN_TILT_DEG = 60.0
STAND_HEIGHT = 0.30


def upright_mask(env, max_tilt_deg: float = FALLEN_TILT_DEG) -> torch.Tensor:
    """1 where the trunk tilt is below max_tilt_deg, else 0."""
    gz = env.scene["robot"].data.projected_gravity_b.torch[:, 2]
    return (-gz > math.cos(math.radians(max_tilt_deg))).float()


def reset_fallen_fraction(env, env_ids, fraction, pose_range, velocity_range, asset_cfg=SceneEntityCfg("robot")):
    """Reset a random fraction of the resetting envs into a uniformly random orientation (runs after the normal reset)."""
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    pick = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
    if len(pick):
        core.reset_root_state_with_random_orientation(env, pick, pose_range, velocity_range, asset_cfg)


def upright_recovery(env, stand_height: float = STAND_HEIGHT, max_tilt_deg: float = FALLEN_TILT_DEG):
    """Paid only while fallen: (uprightness in [0, 1] + base height / stand_height clamped to [0, 1]) / 2."""
    d = env.scene["robot"].data
    up = (1.0 - d.projected_gravity_b.torch[:, 2]) / 2.0
    h = ((d.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]) / stand_height).clamp(0.0, 1.0)
    return (1.0 - upright_mask(env, max_tilt_deg)) * (up + h) / 2.0


def gated_track_linear(env, command_name, variance=0.25):
    return mjlab_style.track_linear(env, command_name, variance) * upright_mask(env)


def gated_track_angular(env, command_name, variance=0.5):
    return mjlab_style.track_angular(env, command_name, variance) * upright_mask(env)


def gated_posture(env, command_name, asset_cfg):
    return mjlab_style.posture(env, command_name, asset_cfg) * upright_mask(env)


class GatedGaitReward(rl_rewards.GaitReward):
    def __call__(self, env, std, command_name, max_err, velocity_threshold, command_threshold, synced_feet_pair_names,
                 asset_cfg, sensor_cfg):
        return super().__call__(env, std, command_name, max_err, velocity_threshold, command_threshold,
                                synced_feet_pair_names, asset_cfg, sensor_cfg) * upright_mask(env)


class GatedSwingPeakTouchdownBonus(gait_quality.SwingPeakTouchdownBonus):
    def __call__(self, env, command_name, asset_cfg, sensor_cfg, target_lift=0.05, min_air_time=0.2, peaked=False):
        return super().__call__(env, command_name, asset_cfg, sensor_cfg, target_lift, min_air_time, peaked) * upright_mask(env)


_GATED = {
    "track_lin_vel_xy_exp": (mjlab_style.track_linear, gated_track_linear),
    "track_ang_vel_z_exp": (mjlab_style.track_angular, gated_track_angular),
    "mj_posture": (mjlab_style.posture, gated_posture),
    "feet_gait": (rl_rewards.GaitReward, GatedGaitReward),
    "swing_peak_bonus": (gait_quality.SwingPeakTouchdownBonus, GatedSwingPeakTouchdownBonus),
}


def apply_fall_recovery_a(cfg) -> None:
    cfg.terminations.illegal_contact = None
    assert cfg.terminations.fell_over is None
    cfg.events.reset_fallen = Event(
        func=reset_fallen_fraction,
        mode="reset",
        params={
            "fraction": 0.2,
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.1, 0.1)},
            "velocity_range": {},
        },
    )


def apply_fall_recovery_b(cfg) -> None:
    apply_fall_recovery_a(cfg)
    for name, (orig, gated) in _GATED.items():
        term = getattr(cfg.rewards, name)
        assert term.func is orig, (name, term.func)
        term.func = gated
    cfg.rewards.upright_recovery = Rew(func=upright_recovery, weight=1.0, params={})


@configclass
class UnitreeGo2R27AEnvCfg(UnitreeGo2R23BEnvCfg):
    """A: R23B without base-contact termination, 20% fallen resets."""

    def __post_init__(self):
        super().__post_init__()
        apply_fall_recovery_a(self)


@configclass
class UnitreeGo2R27BEnvCfg(UnitreeGo2R23BEnvCfg):
    """B: A + upright gating of the positive terms + upright-recovery reward."""

    def __post_init__(self):
        super().__post_init__()
        apply_fall_recovery_b(self)
