"""R12 gait children of R9 L1 (D-033): foot lift and cadence."""
from isaaclab.managers import RewardTermCfg as Rew, SceneEntityCfg
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.mdp import gait_quality, rewards as rl_rewards
from .r9_env_cfg import UnitreeGo2R9L1EnvCfg


@configclass
class UnitreeGo2R12GAEnvCfg(UnitreeGo2R9L1EnvCfg):
    """GA: mjlab clearance cost weight -1 -> -3."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_clearance_cost.weight = -3.0


@configclass
class UnitreeGo2R12GBEnvCfg(UnitreeGo2R9L1EnvCfg):
    """GB: replace the speed-weighted clearance cost by a speed-independent swing-height deficit (target .10 m)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_clearance_cost = Rew(
            func=gait_quality.swing_clearance_deficit,
            weight=-2.0,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "target_height": 0.10,
            },
        )


@configclass
class UnitreeGo2R12GCEnvCfg(UnitreeGo2R9L1EnvCfg):
    """GC: add feet_air_time (weight .5, threshold .25 s) to lengthen swings and lower cadence."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_air_time = Rew(
            func=rl_rewards.feet_air_time,
            weight=0.5,
            params={
                "command_name": "base_velocity",
                "threshold": 0.25,
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            },
        )
