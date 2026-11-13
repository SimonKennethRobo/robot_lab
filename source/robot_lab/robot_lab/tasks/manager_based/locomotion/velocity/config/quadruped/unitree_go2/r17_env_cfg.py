"""R17 (F-037, D-038): train with the MuJoCo-eval foot contact model.

rl_sar go2.xml (the MuJoCo eval/deploy model) gives the feet condim 6 with friction .4/.02/.01
(sliding/torsional/rolling). Newton's MuJoCo solver defaults every shape to condim 3, so the
training contact has no torsional or rolling resistance. R17A authors mjc:condim=6 on the foot
collision prims and torsional .02 / rolling .01 on the robot material; the sliding friction keeps
its existing randomization (.3-1.6 on the feet).
"""
from isaaclab.utils import configclass
from isaaclab_newton.sim import NewtonMaterialCfg
from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from .r14_env_cfg import UnitreeGo2R14AEnvCfg


def apply_eval_foot_contact(cfg):
    spawn = cfg.scene.robot.spawn
    spawn.collision_props = {"/.*_foot.*": [MujocoCollisionCfg(condim=6)]}
    spawn.physics_material = [NewtonMaterialCfg(torsional_friction=0.02, rolling_friction=0.01)]


@configclass
class UnitreeGo2R17AEnvCfg(UnitreeGo2R14AEnvCfg):
    """A: R13a recipe (R14A) + eval-matched foot contact (condim 6, torsional .02, rolling .01)."""

    def __post_init__(self):
        super().__post_init__()
        apply_eval_foot_contact(self)
