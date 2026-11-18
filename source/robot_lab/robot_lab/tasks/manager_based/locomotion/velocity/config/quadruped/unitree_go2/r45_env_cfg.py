"""R45 (experiments/GO2/20261118_r45_w1_wrench_a2_lateral, D-098): reset wrench on the R43 recipe; wide tracking term.

The R43/R44 recipe is task Go2-R23A plus CLI overrides (resets, termination, reward weights). R45 needs two items a
CLI override cannot add:
W:  R23A + the original robot_lab reset external force/torque on the trunk (+-10 N, +-10 N m), as R24B/R25b.
WW: W + a second linear-velocity tracking term with a wide kernel (variance 1.0, weight .5), next to the unchanged
    narrow term, so that large velocity errors still give a gradient (F-092).
Everything else (resets, contact termination, narrow-kernel variance) stays a CLI override, as in R43/R44.
"""
import copy

from isaaclab.envs import mdp as core
from isaaclab.managers import EventTermCfg as Event, SceneEntityCfg
from isaaclab.utils import configclass

from .r23_env_cfg import UnitreeGo2R23AEnvCfg


@configclass
class UnitreeGo2R45WEnvCfg(UnitreeGo2R23AEnvCfg):
    """W: R23A + reset external force/torque on the trunk as in the original robot_lab Go2 task."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_apply_external_force_torque = Event(
            func=core.apply_external_force_torque,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=[self.base_link_name]),
                "force_range": (-10.0, 10.0),
                "torque_range": (-10.0, 10.0),
            },
        )


@configclass
class UnitreeGo2R45WWEnvCfg(UnitreeGo2R45WEnvCfg):
    """WW: W + wide auxiliary linear-velocity tracking term (variance 1.0, weight .5)."""

    def __post_init__(self):
        super().__post_init__()
        wide = copy.deepcopy(self.rewards.track_lin_vel_xy_exp)
        wide.weight = 0.5
        wide.params = {**wide.params, "variance": 1.0}
        self.rewards.track_lin_vel_xy_wide = wide
