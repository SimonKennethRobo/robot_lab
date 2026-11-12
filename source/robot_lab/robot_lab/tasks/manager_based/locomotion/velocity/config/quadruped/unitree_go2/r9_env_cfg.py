"""R9 single-knob children of the frozen R8 M1 recipe."""
from isaaclab.utils import configclass
from .mjlab_style_env_cfg import UnitreeGo2MjlabRobustEnvCfg


@configclass
class UnitreeGo2R9L1EnvCfg(UnitreeGo2MjlabRobustEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.params['variance'] = 0.0625


@configclass
class UnitreeGo2R9L2EnvCfg(UnitreeGo2MjlabRobustEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate_l2.weight = -0.01


@configclass
class UnitreeGo2R9L3EnvCfg(UnitreeGo2MjlabRobustEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.xy_zero_threshold = 0.0
