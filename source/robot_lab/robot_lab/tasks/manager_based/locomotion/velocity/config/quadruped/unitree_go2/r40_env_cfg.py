"""R40 (D-078): self-righting as the main line, push robustness may drop.

Earlier attempts gave exposure to fallen states (R27A 20% SO(3) resets, R34 full roll/pitch resets) or a gated
upright reward that only pays while fallen (R27B); none produced self-righting (get-up 0/48, F-066, F-071, F-076).
R40 adds an ungated, dense shaping that pays for uprightness and base height at every step, so a lying robot has
a gradient toward standing and the upright policy keeps paying for staying up.

B: R27A (no contact termination, fallen resets) + the dense upright/height shaping. Fallen fraction and reset
   orientation range come from the CLI (``env.events.reset_fallen.params.fraction``,
   ``env.events.randomize_reset_base.params.pose_range.{roll,pitch}``).
A: dedicated get-up skill from scratch: every reset starts in a uniformly random orientation dropped from
   0.25 m, standing commands only, 8 s episodes, no contact termination, the same shaping.
"""
import torch
from isaaclab.managers import EventTermCfg as Event
from isaaclab.managers import RewardTermCfg as Rew
from isaaclab.utils import configclass

from .r23_env_cfg import UnitreeGo2R23BEnvCfg
from .r27_env_cfg import UnitreeGo2R27AEnvCfg, apply_fall_recovery_a, reset_fallen_fraction

STAND_HEIGHT = 0.30


def upright_dense(env, power: float = 2.0) -> torch.Tensor:
    """((1 - g_z)/2)^power in [0, 1]: 1 upright, .5 on its side, 0 inverted (g_z is the z of projected gravity in the base frame)."""
    gz = env.scene["robot"].data.projected_gravity_b.torch[:, 2]
    return ((1.0 - gz) / 2.0).clamp(0.0, 1.0) ** power


def height_dense(env, stand_height: float = STAND_HEIGHT) -> torch.Tensor:
    """Base height over the standing height, clamped to [0, 1]."""
    h = env.scene["robot"].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return (h / stand_height).clamp(0.0, 1.0)


def apply_upright_shaping(cfg, upright_weight: float = 2.0, height_weight: float = 1.0) -> None:
    cfg.rewards.upright_dense = Rew(func=upright_dense, weight=upright_weight, params={})
    cfg.rewards.height_dense = Rew(func=height_dense, weight=height_weight, params={})


@configclass
class UnitreeGo2R40BEnvCfg(UnitreeGo2R27AEnvCfg):
    """B: R27A + dense upright/height shaping (resets set from the CLI)."""

    def __post_init__(self):
        super().__post_init__()
        apply_upright_shaping(self)


@configclass
class UnitreeGo2R40AEnvCfg(UnitreeGo2R23BEnvCfg):
    """A: dedicated get-up skill: all resets lying (random SO(3)), standing commands, 8 s episodes."""

    def __post_init__(self):
        super().__post_init__()
        apply_fall_recovery_a(self)
        self.events.reset_fallen = Event(
            func=reset_fallen_fraction,
            mode="reset",
            params={
                "fraction": 1.0,
                "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.25, 0.25)},
                "velocity_range": {},
            },
        )
        self.commands.base_velocity.rel_standing_envs = 1.0
        self.episode_length_s = 8.0
        apply_upright_shaping(self)
