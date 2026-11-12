"""Three isolated Newton gait experiments; default Go2 task is unchanged."""

from copy import deepcopy

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.envs.mdp import illegal_contact
from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.actuator_delay import (
    NativeDelayedDCMotorCfg,
    randomize_native_delay,
)
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.command_experiments import GaitVelocityCommandCfg
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.gait_experiments import (
    moving_foot_clearance,
    moving_foot_clearance_linear,
    step_duration_cost,
    world_foot_slide,
)

from .flat_env_cfg import UnitreeGo2FlatEnvCfg


@configclass
class UnitreeGo2FlatDelayEnvCfg(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        assert self.sim.use_newton_actuators
        original = self.scene.robot.actuators["legs"]
        params = original.to_dict()
        params.pop("class_type")
        self.scene.robot.actuators["legs"] = NativeDelayedDCMotorCfg(**params, min_delay=0, max_delay=8)
        command = self.commands.base_velocity
        self.commands.base_velocity = GaitVelocityCommandCfg(**{
            key: deepcopy(getattr(command, key)) for key in command.to_dict() if key != "class_type"
        })
        self.events.action_delay = EventTerm(
            func=randomize_native_delay, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "delay_steps": (0, 4, 8)},
        )
        if self.__class__.__name__ == "UnitreeGo2FlatDelayEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class UnitreeGo2FlatClearanceDelayEnvCfg(UnitreeGo2FlatDelayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.feet_clearance_cost = RewTerm(
            func=moving_foot_clearance,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"), "command_name": "base_velocity",
                    "target_clearance": 0.05, "foot_radius": 0.022},
        )
        self.rewards.feet_slide.func = world_foot_slide
        if self.__class__.__name__ == "UnitreeGo2FlatClearanceDelayEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class UnitreeGo2FlatDurationDelayEnvCfg(UnitreeGo2FlatClearanceDelayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_duration_cost = RewTerm(
            func=step_duration_cost,
            weight=-0.15,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                    "command_name": "base_velocity", "nominal_period": 0.4, "swing_fraction": 0.45},
        )
        self.disable_zero_weight_rewards()


@configclass
class UnitreeGo2FlatResetDelayEnvCfg(UnitreeGo2FlatDurationDelayEnvCfg):
    """R5 common reset, termination and push changes on the R4 J recipe."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.forward_fraction = 0.2
        self.commands.base_velocity.lateral_fraction = 0.1
        self.commands.base_velocity.yaw_fraction = 0.2
        self.rewards.feet_clearance_cost.params["target_clearance"] = 0.03
        reset = self.events.randomize_reset_base.params["pose_range"]
        reset.update(roll=(-0.5, 0.5), pitch=(-0.5, 0.5), z=(0.0, 0.2))
        self.events.randomize_reset_joints.params["position_range"] = (0.5, 1.5)
        self.terminations.illegal_contact = DoneTerm(
            func=illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 10.0},
        )
        self.events.randomize_push_robot.interval_range_s = (5.0, 6.0)
        self.events.randomize_push_robot.params["velocity_range"] = {
            "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.4, 0.4),
            "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78),
        }


@configclass
class UnitreeGo2FlatResetLinearDelayEnvCfg(UnitreeGo2FlatResetDelayEnvCfg):
    """R5 B: compare the mjlab-form clearance cost against R5 A."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_clearance_cost.func = moving_foot_clearance_linear
        self.rewards.feet_clearance_cost.weight = -1.0
        self.rewards.feet_clearance_cost.params["target_clearance"] = 0.04


@configclass
class UnitreeGo2FlatOldKdDelayEnvCfg(UnitreeGo2FlatResetLinearDelayEnvCfg):
    """R6 P: N recipe with only the September policy's nominal damping."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators["legs"].damping = {
            ".*_hip_joint": 1.0, ".*_thigh_joint": 1.0, ".*_calf_joint": 2.0,
        }


@configclass
class UnitreeGo2FlatOldGainsDelayEnvCfg(UnitreeGo2FlatOldKdDelayEnvCfg):
    """R6 O: N recipe with September nominal stiffness and damping."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators["legs"].stiffness = {
            ".*_hip_joint": 20.0, ".*_thigh_joint": 20.0, ".*_calf_joint": 40.0,
        }
