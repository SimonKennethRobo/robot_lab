"""R47 (experiments/GO2/20261119_r47_recovery_official_ingredients, D-111): official ingredients vs our recipe.

Every piece is deep-copied from the resolved config of the task that owns it, never typed in:
  - official task = UnitreeGo2FlatEnvCfg (RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0)
  - our recipe     = UnitreeGo2R45WWEnvCfg (R46 base, BS overrides are CLI)
Part D (on the official task):
  OT  O + our illegal_contact termination and is_terminated -200
  OA  O + our robot package (actuator, init_state, action scale)
Part T (on R45WW):
  TCU R45WW + the official `upward` reward (weight 1). TC itself is CLI: illegal_contact=null, is_terminated=null.
Part R (on R45WW):
  RA  R45WW + the official robot package (actuator, init_state, action scale)
  RAC RA + the official `upward` reward. The termination removal is CLI, as in TC.
O and OU need no class (OU: env.rewards.upward.weight=0).
"""
import copy

from isaaclab.utils import configclass

from .flat_env_cfg import UnitreeGo2FlatEnvCfg
from .r45_env_cfg import UnitreeGo2R45WWEnvCfg


def _our_package(cfg):
    ours = UnitreeGo2R45WWEnvCfg()
    cfg.scene.robot.actuators = copy.deepcopy(ours.scene.robot.actuators)
    cfg.scene.robot.init_state = copy.deepcopy(ours.scene.robot.init_state)
    cfg.actions.joint_pos.scale = copy.deepcopy(ours.actions.joint_pos.scale)


def _official_package(cfg):
    official = UnitreeGo2FlatEnvCfg()
    cfg.scene.robot.actuators = copy.deepcopy(official.scene.robot.actuators)
    cfg.scene.robot.init_state = copy.deepcopy(official.scene.robot.init_state)
    cfg.actions.joint_pos.scale = copy.deepcopy(official.actions.joint_pos.scale)


def _official_upward(cfg):
    cfg.rewards.upward = copy.deepcopy(UnitreeGo2FlatEnvCfg().rewards.upward)
    assert cfg.rewards.upward.weight == 1.0


@configclass
class UnitreeGo2R47OTEnvCfg(UnitreeGo2FlatEnvCfg):
    """OT: official + our base-contact termination (> 10 N) and is_terminated -200."""

    def __post_init__(self):
        super().__post_init__()
        ours = UnitreeGo2R45WWEnvCfg()
        self.terminations.illegal_contact = copy.deepcopy(ours.terminations.illegal_contact)
        self.rewards.is_terminated = copy.deepcopy(ours.rewards.is_terminated)
        assert self.rewards.is_terminated.weight == -200.0
        self.disable_zero_weight_rewards()  # the official flat class does this only under its own class name


@configclass
class UnitreeGo2R47OAEnvCfg(UnitreeGo2FlatEnvCfg):
    """OA: official + our robot package (IdealPD 20/20/40, Kd 1/1/2, 0.32 m, our joints, uniform action scale .25)."""

    def __post_init__(self):
        super().__post_init__()
        _our_package(self)
        self.disable_zero_weight_rewards()


@configclass
class UnitreeGo2R47TCUEnvCfg(UnitreeGo2R45WWEnvCfg):
    """TCU: R45WW + official `upward` (termination and is_terminated removal are CLI, as TC)."""

    def __post_init__(self):
        super().__post_init__()
        _official_upward(self)


@configclass
class UnitreeGo2R47RAEnvCfg(UnitreeGo2R45WWEnvCfg):
    """RA: R45WW with the official robot package (DCMotor Kp 25 / Kd .5, 0.38 m, thigh .8 / calf -1.5, hip .125)."""

    def __post_init__(self):
        super().__post_init__()
        _official_package(self)


@configclass
class UnitreeGo2R47RACEnvCfg(UnitreeGo2R47RAEnvCfg):
    """RAC: RA + official `upward` (termination and is_terminated removal are CLI, as TC)."""

    def __post_init__(self):
        super().__post_init__()
        _official_upward(self)
