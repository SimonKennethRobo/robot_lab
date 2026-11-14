"""R19 (D-041 loop): gait lift/cadence on the eval-matched contact. Base R18A = R17B task + elliptic cone/impratio 100 (CLI overrides in run.sh).

D-038 targets: cadence about R15B's 2.1 Hz, lift clearly below R15B's ~6 cm. F-039/X-018: the clamped bonus overshoots its target.
"""
from isaaclab.managers import RewardTermCfg as Rew, SceneEntityCfg
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.mdp import gait_quality
from .r17_env_cfg import UnitreeGo2R17BEnvCfg


def _bonus(weight, target_lift, peaked):
    return Rew(
        func=gait_quality.SwingPeakTouchdownBonus,
        weight=weight,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "target_lift": target_lift,
            "min_air_time": 0.2,
            "peaked": peaked,
        },
    )


@configclass
class UnitreeGo2R19AEnvCfg(UnitreeGo2R17BEnvCfg):
    """A: + peaked touchdown bonus, weight 1, target lift 3 cm (pays 1 at 3 cm, 0 at 0 or >= 6 cm)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_peak_bonus = _bonus(1.0, 0.03, True)


@configclass
class UnitreeGo2R19BEnvCfg(UnitreeGo2R17BEnvCfg):
    """B: + R15B clamped touchdown bonus at weight .25 (R15B 1, R16A .5), target 5 cm."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.swing_peak_bonus = _bonus(0.25, 0.05, False)


@configclass
class UnitreeGo2LocoR19EnvCfg(UnitreeGo2R19AEnvCfg):
    """Tagged loco recipe loco-r19 = R19A with its run.sh CLI overrides baked in (D-048: R19A accepted on video).

    Trained as `--task ...-Go2-R19A-v0 physics=newton_mjwarp env.sim.physics.solver_cfg.{njmax=128, nconmax=64,
    cone=elliptic, impratio=100} --num_envs 4096 --max_iterations 2500`; this task needs only --seed.
    """

    def __post_init__(self):
        super().__post_init__()
        solver = self.sim.physics.newton_mjwarp.solver_cfg
        solver.njmax = 128
        solver.nconmax = 64
        solver.cone = "elliptic"
        solver.impratio = 100
        self.sim.physics.default = self.sim.physics.newton_mjwarp
