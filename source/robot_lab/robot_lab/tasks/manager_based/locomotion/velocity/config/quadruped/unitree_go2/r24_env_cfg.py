"""R24 (exploratory, F-054/F-059): next robustness knobs on top of R23A (R21b + M1 robust package).

Launched before R23 is evaluated so the GPUs do not idle (D-041); R23A is therefore an unvalidated base.
A: DC-motor torque-speed saturation on the same PD gains (only the hardware-direction shift in F-059).
B: the original robot_lab reset external force/torque on the trunk (+-10 N, +-10 N m), which M1 also lacks.
C: yaw tracking variance .25 (R22b, F-058: better yaw tracking at no measured cost).
"""
from isaaclab.actuators import DCMotorCfg
from isaaclab.envs import mdp as core
from isaaclab.managers import EventTermCfg as Event, SceneEntityCfg
from isaaclab.utils import configclass

from .r23_env_cfg import UnitreeGo2R23AEnvCfg

# Approximate Go2 motor numbers, same as the hard-disturbance suite's torque_speed shift (F-059).
_SATURATION = {".*_hip_joint": 23.5, ".*_thigh_joint": 23.5, ".*_calf_joint": 45.0}
_NO_LOAD_SPEED = {".*_hip_joint": 30.0, ".*_thigh_joint": 30.0, ".*_calf_joint": 20.0}


@configclass
class UnitreeGo2R24AEnvCfg(UnitreeGo2R23AEnvCfg):
    """A: R23A with the leg actuators as DC motors (torque falls linearly to 0 at the no-load speed)."""

    def __post_init__(self):
        super().__post_init__()
        pd = self.scene.robot.actuators["legs"]
        self.scene.robot.actuators["legs"] = DCMotorCfg(
            joint_names_expr=pd.joint_names_expr,
            stiffness=pd.stiffness,
            damping=pd.damping,
            armature=pd.armature,
            friction=pd.friction,
            actuator_effort_limit=pd.actuator_effort_limit,
            joint_effort_limit=pd.joint_effort_limit,
            joint_velocity_limit=pd.joint_velocity_limit,
            saturation_effort=dict(_SATURATION),
            actuator_velocity_limit=dict(_NO_LOAD_SPEED),
        )


@configclass
class UnitreeGo2R24BEnvCfg(UnitreeGo2R23AEnvCfg):
    """B: R23A + reset external force/torque on the trunk as in the original robot_lab Go2 task."""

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
class UnitreeGo2R24CEnvCfg(UnitreeGo2R23AEnvCfg):
    """C: R23A + yaw tracking variance .25 (R22b)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z_exp.params["variance"] = 0.25


def swap_dc(cfg) -> None:
    """Replace the leg actuators with DC motors (same PD gains and limits, torque-speed saturation)."""
    pd = cfg.scene.robot.actuators["legs"]
    cfg.scene.robot.actuators["legs"] = DCMotorCfg(
        joint_names_expr=pd.joint_names_expr,
        stiffness=pd.stiffness,
        damping=pd.damping,
        armature=pd.armature,
        friction=pd.friction,
        actuator_effort_limit=pd.actuator_effort_limit,
        joint_effort_limit=pd.joint_effort_limit,
        joint_velocity_limit=pd.joint_velocity_limit,
        saturation_effort=dict(_SATURATION),
        actuator_velocity_limit=dict(_NO_LOAD_SPEED),
    )


def add_reset_wrench(cfg) -> None:
    """Original robot_lab reset external force/torque on the trunk."""
    cfg.events.randomize_apply_external_force_torque = Event(
        func=core.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[cfg.base_link_name]),
            "force_range": (-10.0, 10.0),
            "torque_range": (-10.0, 10.0),
        },
    )
