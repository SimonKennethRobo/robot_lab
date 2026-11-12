# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Unitree Go2 with an ARX X5 arm (vel-pose-track v3).

URDF and meshes come from the vel-pose-v2 branch; the Go2 part is identical to
``go2_description.urdf``. ``arm_mount_joint`` uses the hardware measurement (D-030):
x/y/z = 73.07/-0.33/93.59 mm in the Go2 base frame (jackknife SD 0.71/1.41/0.59 mm), the
nominal value for mount randomization. X1 trained with the earlier provisional 0.1/0/0.1 m.
Total mass 19.54 kg, arm 3.45 kg including gripper and camera stand.

Arm joint values (per joint ``x5_joint1..6``):

* stiffness/damping: ARX SDK HOLD gains used on the real arm.
* effort limit: ARX5 SDK ``arx5.yaml`` ``joint_torque_max``.
* velocity limit: 1.2 x the maximum of the 2026-10-06 teleoperation recording;
  joints 1, 5 and 6 are raised to 5.0 rad/s.
"""

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from robot_lab.assets import ROBOT_LAB_ASSETS_DIR

X5_JOINTS = [f"x5_joint{i}" for i in range(1, 7)]


def _per_joint(values):
    return dict(zip(X5_JOINTS, values))


X5_STIFFNESS = _per_joint((80.0, 70.0, 70.0, 30.0, 30.0, 20.0))
X5_DAMPING = _per_joint((2.0, 2.0, 2.0, 1.0, 1.0, 0.7))
X5_EFFORT_LIMIT = _per_joint((30.0, 40.0, 30.0, 15.0, 10.0, 10.0))
X5_VELOCITY_LIMIT = _per_joint((5.0, 5.76, 7.092, 6.456, 5.0, 5.0))
# 1.2 x the maximum over 0.05 s windows of the same teleoperation recording.
X5_ACCELERATION_LIMIT = _per_joint((29.64, 74.4, 89.64, 105.6, 35.4, 30.12))

UNITREE_GO2_X5_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=False,
        asset_path=f"{ROBOT_LAB_ASSETS_DIR}/Robots/unitree/go2_x5_description/urdf/go2_x5.urdf",
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.38),
        joint_pos={
            ".*L_hip_joint": 0.0,
            ".*R_hip_joint": -0.0,
            "F.*_thigh_joint": 0.8,
            "R.*_thigh_joint": 0.8,
            ".*_calf_joint": -1.5,
            # Near the folded rest pose, inside the 0.9 soft limits of joints 2 and 3.
            "x5_joint1": 0.0,
            "x5_joint2": 0.2,
            "x5_joint3": 0.2,
            "x5_joint[4-6]": 0.0,
            "x5_gripper_joint_.*": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": DCMotorCfg(
            joint_names_expr=[".*_(hip|thigh|calf)_joint"],
            joint_effort_limit=1.0e9,
            actuator_effort_limit=23.5,
            saturation_effort=23.5,
            actuator_velocity_limit=30.0,
            stiffness=25.0,
            damping=0.5,
            friction=0.0,
        ),
        "arm": ImplicitActuatorCfg(
            joint_names_expr=X5_JOINTS,
            stiffness=X5_STIFFNESS,
            damping=X5_DAMPING,
            joint_effort_limit=X5_EFFORT_LIMIT,
            actuator_effort_limit=X5_EFFORT_LIMIT,
            joint_velocity_limit=X5_VELOCITY_LIMIT,
            actuator_velocity_limit=X5_VELOCITY_LIMIT,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["x5_gripper_joint_.*"],
            stiffness=200.0,
            damping=5.0,
            joint_effort_limit=20.0,
        ),
    },
)
"""Go2 + ARX X5. Legs default to the Go2 DC motor; the v3 task replaces them with the L1 ideal PD."""
