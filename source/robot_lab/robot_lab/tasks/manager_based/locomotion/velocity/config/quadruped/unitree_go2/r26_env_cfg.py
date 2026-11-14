"""R26 (D-056, F-060): harder training disturbances on R23B, toward the hard-disturbance suite.

R23B keeps the R21b gait and reaches M1-level hard-suite robustness in sim, but training still pushes only the
trunk velocity (+-.5 m/s every 5-6 s). Simon's hardware complaint is about large kicks and leg grabs.
A: trunk push velocity x/y range doubled (+-1.0 m/s), everything else unchanged.
B: sustained random forces on the thigh and calf links (+-20 N per axis, redrawn every 2-4 s), push unchanged.
"""
from isaaclab.envs import mdp as core
from isaaclab.managers import EventTermCfg as Event, SceneEntityCfg
from isaaclab.utils import configclass

from .r23_env_cfg import UnitreeGo2R23BEnvCfg


@configclass
class UnitreeGo2R26AEnvCfg(UnitreeGo2R23BEnvCfg):
    """A: R23B with the interval trunk push x/y velocity range doubled to +-1.0 m/s."""

    def __post_init__(self):
        super().__post_init__()
        vr = self.events.randomize_push_robot.params["velocity_range"]
        vr["x"] = (-1.0, 1.0)
        vr["y"] = (-1.0, 1.0)


@configclass
class UnitreeGo2R26BEnvCfg(UnitreeGo2R23BEnvCfg):
    """B: R23B + sustained per-link leg forces (thigh and calf, +-20 N, redrawn every 2-4 s)."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_leg_wrench = Event(
            func=core.apply_external_force_torque,
            mode="interval",
            interval_range_s=(2.0, 4.0),
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=[".*_thigh", ".*_calf"]),
                "force_range": (-20.0, 20.0),
                "torque_range": (0.0, 0.0),
            },
        )
