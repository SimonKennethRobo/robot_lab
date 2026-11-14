"""X9 (F-057, F-060): the R23B termination change on the X robot.

The X line inherits R9 L1 (M1), so it already has the M1 resets and mass/gain randomization. Its remaining
difference to R23B is the termination: X terminates at tilt > 70 deg or base height < .12 m (x5.fell), R23B
only on base contact (no tilt termination). Base contact cannot be used on X (the arm touches the base), so
X9 keeps the height criterion and removes the tilt criterion: the policy experiences the recovery from tilts.
"""
from isaaclab.utils import configclass

from .x5_pose_env_cfg import UnitreeGo2X5PoseX2aEnvCfg


@configclass
class UnitreeGo2X5PoseX2aNoTiltEnvCfg(UnitreeGo2X5PoseX2aEnvCfg):
    """X2a with the fell termination on base height only (tilt criterion off)."""

    def __post_init__(self):
        super().__post_init__()
        self.terminations.fell.params = {"max_tilt_deg": 180.0, "min_height": 0.12}
