"""R25 (F-060): the R24 knobs on R23B instead of R23A.

R23A (full M1 robust package) does not walk; R23B (M1 resets + base-only termination, no mass/gain DR) walks,
keeps the R21 gait/tracking items and has the lowest hard-disturbance fall rate of the R23 children.
A: DC-motor torque-speed saturation. B: reset external force/torque on the trunk. C: yaw variance .25.
"""
from isaaclab.utils import configclass

from .r23_env_cfg import UnitreeGo2R23BEnvCfg
from .r24_env_cfg import add_reset_wrench, swap_dc


@configclass
class UnitreeGo2R25AEnvCfg(UnitreeGo2R23BEnvCfg):
    """A: R23B + DC-motor leg actuators (same PD gains, torque-speed saturation)."""

    def __post_init__(self):
        super().__post_init__()
        swap_dc(self)


@configclass
class UnitreeGo2R25BEnvCfg(UnitreeGo2R23BEnvCfg):
    """B: R23B + reset external force/torque on the trunk (+-10 N, +-10 N m)."""

    def __post_init__(self):
        super().__post_init__()
        add_reset_wrench(self)


@configclass
class UnitreeGo2R25CEnvCfg(UnitreeGo2R23BEnvCfg):
    """C: R23B + yaw tracking variance .25."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z_exp.params["variance"] = 0.25
