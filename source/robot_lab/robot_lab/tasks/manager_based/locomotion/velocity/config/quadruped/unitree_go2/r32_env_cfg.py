"""R32 (PLAN experiments/GO2/20261115_r32_r27a_milddr, D-063): R27A + mild model-error randomization.

A: R27A + base mass add -1..+3 kg (robot_lab/M1 range) + actuator Kp/Kd scale .8-1.25 at reset
   (M1/robot_lab use .5-2; R23A with the full package did not walk, F-060). Link masses are not randomized.
"""

from __future__ import annotations

import copy

from isaaclab.utils import configclass

from .gait_delay_env_cfg import UnitreeGo2FlatResetLinearDelayEnvCfg
from .r27_env_cfg import UnitreeGo2R27AEnvCfg

GAIN_RANGE = (0.8, 1.25)
BASE_MASS_ADD = (-1.0, 3.0)


@configclass
class UnitreeGo2R32AEnvCfg(UnitreeGo2R27AEnvCfg):
    """A: R27A + base mass add -1..+3 kg + actuator Kp/Kd x.8-1.25."""

    def __post_init__(self):
        super().__post_init__()
        robust = UnitreeGo2FlatResetLinearDelayEnvCfg()
        self.events.randomize_rigid_body_mass_base = copy.deepcopy(robust.events.randomize_rigid_body_mass_base)
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = BASE_MASS_ADD
        self.events.randomize_actuator_gains = copy.deepcopy(robust.events.randomize_actuator_gains)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = GAIN_RANGE
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = GAIN_RANGE
        assert self.events.randomize_rigid_body_mass_others is None
        assert self.events.action_delay is None
