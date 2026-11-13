"""R14 (D-034): confirm the R13a gait recipe (M0 reward package + L1 linear variance .0625) and add feet_air_time."""
from isaaclab.managers import RewardTermCfg as Rew, SceneEntityCfg
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.mdp import rewards as rl_rewards
from .mjlab_style_env_cfg import UnitreeGo2MjlabStyleEnvCfg


@configclass
class UnitreeGo2R14AEnvCfg(UnitreeGo2MjlabStyleEnvCfg):
    """R13a recipe as a config class: M0 + track_linear variance .0625."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.params["variance"] = 0.0625


@configclass
class UnitreeGo2R14CEnvCfg(UnitreeGo2R14AEnvCfg):
    """R13a + feet_air_time (weight .5, threshold .25 s), the R12GC term."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_air_time = Rew(
            func=rl_rewards.feet_air_time,
            weight=0.5,
            params={"command_name": "base_velocity", "threshold": 0.25,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
