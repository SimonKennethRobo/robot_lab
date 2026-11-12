"""R11 children of R9 L1 (D-028 campaign): seed replicate, sampler threshold, roll/pitch-rate penalty."""
from isaaclab.utils import configclass
from .r9_env_cfg import UnitreeGo2R9L1EnvCfg


@configclass
class UnitreeGo2R11BEnvCfg(UnitreeGo2R9L1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.xy_zero_threshold = 0.0


@configclass
class UnitreeGo2R11CEnvCfg(UnitreeGo2R9L1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.ang_vel_xy_l2.weight = -0.1
