"""R49 (experiments/GO2/20261121_r49_scratch_speed, D-119/D-120): scratch speed arms on the R48 SCT base.

Base B = UnitreeGo2R48SCTEnvCfg + BS CLI overrides (terminations and is_terminated on until env step 60 000, then off).
CLI-only arms (CL clip_actions=10, TW tracking weights, NF no flat_orientation, T1/T5 contact_termination num_steps, AR1 action_rate weight, E8 num_envs, RT = R47TCU fine-tune) need no class.
Classes here (knobs that need a curriculum term or a function swap):
  CLL  SCT + action-clip curriculum: clip_actions (CLI, 10) is applied only from env step 60 000 (iteration 2500)
  PG   SCT + the R48 posture gate on the same term set as R48 PG (is_terminated stays ungated, as in R48)
  AR   SCT + action_rate_l2 -0.01 until env step 120 000 (iteration 5000), then -0.05 (TCU) via modify_reward_weight
  ALL  SCT + PG + AR (CL and TW are CLI overrides added in the arm table)
"""
import isaaclab.envs.mdp as il_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.clip_curriculum import ActionClipSwitch, install_wrapper_gate
from .r48_env_cfg import PG_UNGATED, PG_WRAPPERS, UnitreeGo2R48SCTEnvCfg

install_wrapper_gate()

AR_LOW = -0.01
AR_STEPS = 120000


def apply_posture_gate(cfg):
    for name, term in cfg.rewards.__dict__.items():
        if term is None or name in PG_UNGATED or name == "is_terminated":
            continue
        assert term.func in PG_WRAPPERS, f"PG: no gated wrapper for {name} ({term.func})"
        term.func = PG_WRAPPERS[term.func]


def apply_action_rate_schedule(cfg):
    assert cfg.rewards.action_rate_l2.weight == -0.05
    cfg.rewards.action_rate_l2.weight = AR_LOW
    cfg.curriculum.action_rate = CurrTerm(
        func=il_mdp.modify_reward_weight, params={"term_name": "action_rate_l2", "weight": -0.05, "num_steps": AR_STEPS}
    )


@configclass
class UnitreeGo2R49CLLEnvCfg(UnitreeGo2R48SCTEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.curriculum.action_clip = CurrTerm(func=ActionClipSwitch, params={"num_steps": 60000})


@configclass
class UnitreeGo2R49PGEnvCfg(UnitreeGo2R48SCTEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_posture_gate(self)


@configclass
class UnitreeGo2R49AREnvCfg(UnitreeGo2R48SCTEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_action_rate_schedule(self)


@configclass
class UnitreeGo2R49ALLEnvCfg(UnitreeGo2R48SCTEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_posture_gate(self)
        apply_action_rate_schedule(self)
