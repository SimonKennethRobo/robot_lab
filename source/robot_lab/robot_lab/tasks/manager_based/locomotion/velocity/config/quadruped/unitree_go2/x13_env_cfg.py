"""X13 (experiments/GO2/20261122_x13_go2x5_rc2_base, D-126/D-127): RC-2 ingredients on the Go2-X5 recipe.

Thin classes on Go2X5-PoseX2aNoTilt (XS) for the knobs a CLI override cannot add. Each reuses the term, function and parameters of
the r45/r47/r48 modules (deep-copied from the task that owns them, never retyped):
  Up  I2 official `upward` reward (weight 1)                          (r47 _official_upward)
  CT  I4 base-contact termination > 10 N + is_terminated -200 until env step 60 000, then off (r48 SCT package); the height fall stays
  SP  I6 swing_peak_bonus (target .03 m, min air .2 s, weight 2)       (copied from UnitreeGo2R48SCTEnvCfg)
  LV  I7 linear-velocity variance .0625 plus the wide term (variance 1, weight .5)   (as r45 WW)
  EW  I8 reset-time trunk wrench +-10 N / +-10 N m                     (copied from UnitreeGo2R45WEnvCfg)
Go2X5-PoseRC2 = UnitreeGo2R48SCTEnvCfg + apply_x5: RC-2's own base-contact termination stays, no height fall, track_tilt replaces flat_orientation.
"""
import copy

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from .r45_env_cfg import UnitreeGo2R45WEnvCfg
from .r47_env_cfg import _official_upward
from .r48_env_cfg import UnitreeGo2R48SCTEnvCfg, contact_termination_until
from .x5_pose_env_cfg import apply_x5
from .x9_env_cfg import UnitreeGo2X5PoseX2aNoTiltEnvCfg


@configclass
class UnitreeGo2X5PoseX2aNoTiltUpEnvCfg(UnitreeGo2X5PoseX2aNoTiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _official_upward(self)


@configclass
class UnitreeGo2X5PoseX2aNoTiltCTEnvCfg(UnitreeGo2X5PoseX2aNoTiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        sct = UnitreeGo2R48SCTEnvCfg()
        assert self.terminations.illegal_contact is None and self.rewards.is_terminated.weight == -200.0
        self.terminations.illegal_contact = copy.deepcopy(sct.terminations.illegal_contact)
        self.rewards.is_terminated = copy.deepcopy(sct.rewards.is_terminated)
        self.curriculum.contact_termination = CurrTerm(func=contact_termination_until, params={"num_steps": 60000})


@configclass
class UnitreeGo2X5PoseX2aNoTiltSPEnvCfg(UnitreeGo2X5PoseX2aNoTiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        sct = UnitreeGo2R48SCTEnvCfg()
        assert getattr(self.rewards, "swing_peak_bonus", None) is None
        self.rewards.swing_peak_bonus = copy.deepcopy(sct.rewards.swing_peak_bonus)
        self.rewards.swing_peak_bonus.weight = 2.0  # RC-2 sets the weight by CLI (BS recipe)


@configclass
class UnitreeGo2X5PoseX2aNoTiltLVEnvCfg(UnitreeGo2X5PoseX2aNoTiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.params["variance"] = 0.0625
        wide = copy.deepcopy(self.rewards.track_lin_vel_xy_exp)
        wide.weight = 0.5
        wide.params = {**wide.params, "variance": 1.0}
        self.rewards.track_lin_vel_xy_wide = wide


@configclass
class UnitreeGo2X5PoseX2aNoTiltEWEnvCfg(UnitreeGo2X5PoseX2aNoTiltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        w = UnitreeGo2R45WEnvCfg()
        assert getattr(self.events, "randomize_apply_external_force_torque", None) is None
        self.events.randomize_apply_external_force_torque = copy.deepcopy(w.events.randomize_apply_external_force_torque)


@configclass
class UnitreeGo2X5PoseRC2EnvCfg(UnitreeGo2R48SCTEnvCfg):
    """RC-2 base (R48 SCT task; the BS recipe overrides are CLI as for RC-2) with the X5 additions."""

    x5_ramp_updates: int = 1000
    x5_pose_ramp_updates: int | None = None
    x5_steps_per_update: int = 24
    x5_arm_hold_until_updates: int = 0
    x5_ramp_start_updates: int = 0
    x5_use_ik_reference: bool = True
    x5_policy_arm_obs: bool = True

    def __post_init__(self):
        super().__post_init__()
        contact = copy.deepcopy(self.terminations.illegal_contact)
        apply_x5(self)
        self.terminations.illegal_contact = contact  # RC-2's own base-only contact termination (threshold 10 N), curriculum-switched off
        self.terminations.fell = None  # no height fall
        # RC-2's wide term (added by R45WW before apply_x5) follows the X convention of the narrow term: yaw-frame linear tracking
        self.rewards.track_lin_vel_xy_wide.func = self.rewards.track_lin_vel_xy_exp.func
