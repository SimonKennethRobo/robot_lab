"""R16 (D-037): weaker R15B touchdown swing-peak bonus, one knob each, to trade lift for push recovery and energy."""
from isaaclab.utils import configclass

from .r15_env_cfg import UnitreeGo2R15BEnvCfg


@configclass
class UnitreeGo2R16AEnvCfg(UnitreeGo2R15BEnvCfg):
    """A: R15B with bonus weight 1 -> .5 (target lift 5 cm, min air .2 s unchanged)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_peak_bonus.weight = 0.5


@configclass
class UnitreeGo2R16BEnvCfg(UnitreeGo2R15BEnvCfg):
    """B: R15B with target lift 5 cm -> 4 cm (weight 1, min air .2 s unchanged)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_peak_bonus.params["target_lift"] = 0.04
