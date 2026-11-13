"""R15 loco design (experiments/GO2/20261113_r15_loco_design/DESIGN.md): single-knob children of the R13a/R14A recipe."""
from isaaclab.managers import RewardTermCfg as Rew, SceneEntityCfg
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.mdp import gait_quality
from .r14_env_cfg import UnitreeGo2R14AEnvCfg


@configclass
class UnitreeGo2R15AEnvCfg(UnitreeGo2R14AEnvCfg):
    """A: yaw tracking weight 1 -> 2, variance kept at .5 (X-004: sharpening the variance to .125 hurt lateral tracking on L1)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z_exp.weight = 2.0


@configclass
class UnitreeGo2R15BEnvCfg(UnitreeGo2R14AEnvCfg):
    """B: + touchdown bonus scaled by the swing's peak lift above lift-off height (no per-tick term)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_peak_bonus = Rew(
            func=gait_quality.SwingPeakTouchdownBonus,
            weight=1.0,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "target_lift": 0.05,
                "min_air_time": 0.2,
            },
        )
