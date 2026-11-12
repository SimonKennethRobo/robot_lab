"""R10 single-knob children of R9 L1 (linear tracking variance .0625)."""
from isaaclab.utils import configclass
from .r9_env_cfg import UnitreeGo2R9L1EnvCfg


@configclass
class UnitreeGo2R10O1EnvCfg(UnitreeGo2R9L1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.mjlab_active_threshold = 0.03


@configclass
class UnitreeGo2R10O2EnvCfg(UnitreeGo2R9L1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z_exp.params['variance'] = 0.125


@configclass
class UnitreeGo2R10O3EnvCfg(UnitreeGo2R9L1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.ang_vel_xy_l2.weight = -0.2
