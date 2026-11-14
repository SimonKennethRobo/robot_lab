"""R23 (F-054, F-055): restore the M1 robust package on the R21b recipe.

Hardware: R18/R21b fall under pushes that the original robot_lab policy survives (F-054). Simon rated
M1 (= M0 + robust package) best at disturbance rejection on 2026-11-11 (F-055). The R14+ line inherits
M0, so it trains without mass/gain randomization, with flat motionless resets, and terminates on any
non-foot contact or tilt > 70 deg. R21b = R19A + joint friction .2 (CLI override, run.sh).

A: the whole M1 robust package (UnitreeGo2MjlabRobustEnvCfg, copied item by item).
B: only resets and terminations of that package (recovery-state exposure).
C: only mass and actuator-gain randomization of that package (model-error margin).
"""
import copy

from isaaclab.utils import configclass

from .gait_delay_env_cfg import UnitreeGo2FlatResetLinearDelayEnvCfg
from .r19_env_cfg import UnitreeGo2R19AEnvCfg

_RESET_ITEMS = ("randomize_reset_base", "randomize_reset_joints")
_DR_ITEMS = ("randomize_rigid_body_mass_base", "randomize_rigid_body_mass_others", "randomize_actuator_gains")


def _apply(cfg, events: tuple[str, ...], terminations: bool) -> None:
    robust = UnitreeGo2FlatResetLinearDelayEnvCfg()
    for name in events:
        setattr(cfg.events, name, copy.deepcopy(getattr(robust.events, name)))
    if terminations:
        cfg.terminations.illegal_contact = copy.deepcopy(robust.terminations.illegal_contact)
        cfg.terminations.fell_over = None
    assert cfg.events.action_delay is None


@configclass
class UnitreeGo2R23AEnvCfg(UnitreeGo2R19AEnvCfg):
    """A: R19A + full M1 robust package (resets, terminations, mass and gain randomization)."""

    def __post_init__(self):
        super().__post_init__()
        _apply(self, _RESET_ITEMS + _DR_ITEMS, terminations=True)


@configclass
class UnitreeGo2R23BEnvCfg(UnitreeGo2R19AEnvCfg):
    """B: R19A + M1 resets (tilted, moving, joint scale .5-1.5) + M1 terminations (base contact only, no tilt)."""

    def __post_init__(self):
        super().__post_init__()
        _apply(self, _RESET_ITEMS, terminations=True)


@configclass
class UnitreeGo2R23CEnvCfg(UnitreeGo2R19AEnvCfg):
    """C: R19A + M1 mass (base add -1..+3 kg, links x.7-1.3) and actuator gain (x.5-2) randomization."""

    def __post_init__(self):
        super().__post_init__()
        _apply(self, _DR_ITEMS, terminations=False)
