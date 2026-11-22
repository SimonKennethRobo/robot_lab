"""Go2 + ARX X5 body-pose locomotion on top of the L1 mjlab-style recipe (vel-pose-track v3).

The leg policy tracks ``base_velocity`` [vx, vy, wz] plus ``base_pose`` [height, roll, pitch] while an exogenous generator drives
the six arm joints. Kinematics and the arm generator live in :mod:`.x5_kinematics`.
"""

from __future__ import annotations

import math

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, yaw_quat

from .mjlab_style import active, centroidal_momentum
from .x5_kinematics import (
    ARM_JOINT_NAMES,
    LEG_JOINT_NAMES,
    ArmTargetGenerator,
    SmoothedArmTargetGenerator,
    make_feasible,
    nominal_stance,
    pose_reference,
)


def ramp_intensity(env, kind: str = "arm") -> float:
    """Linear ramp in PPO updates, shared by arm speed/range and pose range.

    X6: ``x5_pose_ramp_updates`` (if set) gives the pose command its own ramp, e.g. 1 = full range at once
    when resuming a policy already trained at full pose range.
    """
    updates = getattr(env.cfg, "x5_ramp_updates", 0)
    if kind == "pose" and getattr(env.cfg, "x5_pose_ramp_updates", None) is not None:
        updates = env.cfg.x5_pose_ramp_updates
    if updates <= 0:
        return 1.0
    # X11 (default 0 = unchanged): start the ramp at this many PPO updates, so a resumed policy already trained at that
    # intensity does not re-ramp from zero (the counter restarts at zero on every resume).
    done = env.common_step_counter / env.cfg.x5_steps_per_update + getattr(env.cfg, "x5_ramp_start_updates", 0)
    # X13 (default 0 = unchanged): the arm ramp starts only after this many PPO updates (intensity 0 before); the pose ramp is not shifted.
    if kind == "arm":
        done -= getattr(env.cfg, "x5_arm_hold_until_updates", 0)
    return max(0.0, min(1.0, done / updates))


class BodyPoseCommand(CommandTerm):
    """Absolute base height, roll and pitch ``(N, 3)``, sampled inside the IK-feasible set.

    A separate term from ``base_velocity`` so every L1 term that takes the norm of the velocity
    command (``feet_gait``, the mjlab ``active`` gate, ...) is unaffected by the pose channel.
    It also stores the IK leg reference for the sampled pose (``joint_pos_ref``, all joints).
    """

    cfg: BodyPoseCommandCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.leg_ids = torch.as_tensor(self.robot.find_joints(LEG_JOINT_NAMES, preserve_order=True)[0], device=self.device)
        default = self.robot.data.default_joint_pos.torch
        self.stance, self.nominal_height = nominal_stance(default[0, self.leg_ids])
        self.nominal = torch.tensor([self.nominal_height, 0.0, 0.0], device=self.device)
        self.pose = self.nominal.repeat(self.num_envs, 1)
        self.joint_pos_ref = default.clone()
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_tilt"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self):
        return self.pose

    def _resample_command(self, env_ids):
        ids = env_ids if isinstance(env_ids, torch.Tensor) else torch.arange(self.num_envs, device=self.device)[env_ids]
        if len(ids) == 0:
            return
        c = self.cfg
        low = torch.tensor([c.height_range[0], c.roll_range[0], c.pitch_range[0]], device=self.device)
        high = torch.tensor([c.height_range[1], c.roll_range[1], c.pitch_range[1]], device=self.device)
        sample = low + torch.rand(len(ids), 3, device=self.device) * (high - low)
        pose = self.nominal + ramp_intensity(self._env, "pose") * (sample - self.nominal)
        pose[torch.rand(len(ids), device=self.device) < c.nominal_pose_fraction] = self.nominal
        pose = make_feasible(pose, self.nominal, self.stance)
        self.pose[ids] = pose
        q_ref, _ = pose_reference(pose, self.stance)
        self.joint_pos_ref[ids[:, None], self.leg_ids] = q_ref

    def _update_command(self):
        pass

    def _update_metrics(self):
        height = self.robot.data.root_pos_w.torch[:, 2] - self._env.scene.env_origins[:, 2]
        steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        self.metrics["error_height"] += (height - self.pose[:, 0]).abs() / steps
        self.metrics["error_tilt"] += tilt_error(self._env, self.pose) / steps


@configclass
class BodyPoseCommandCfg(CommandTermCfg):
    class_type: type = BodyPoseCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (4.0, 8.0)
    height_range: tuple[float, float] = (0.22, 0.36)
    roll_range: tuple[float, float] = (-0.2, 0.2)
    pitch_range: tuple[float, float] = (-0.4, 0.4)  # D-027
    nominal_pose_fraction: float = 0.2


def tilt_error(env, pose):
    """Angle between commanded and measured gravity directions in the base frame (yaw-free)."""
    data = env.scene["robot"].data
    target = quat_from_euler_xyz(pose[:, 1], pose[:, 2], torch.zeros_like(pose[:, 1]))
    gravity = quat_apply_inverse(target, torch.nn.functional.normalize(data.GRAVITY_VEC_W.torch, dim=-1))
    return (gravity * data.projected_gravity_b.torch).sum(-1).clamp(-1, 1).acos()


class ArmLegAction(JointPositionAction):
    """Twelve policy leg targets; the six X5 joints follow ``ArmTargetGenerator``; grippers hold.

    The arm drive models the real ARX controller: implicit PD on the generator position, plus
    (optional) the generator velocity as velocity target and gravity-compensation feedforward
    torque clipped to each joint's effort limit.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = self._asset
        self.arm_ids = robot.find_joints(cfg.arm_joint_names, preserve_order=True)[0]
        lim = robot.data.joint_pos_limits.torch[:, self.arm_ids]
        margin = cfg.arm_limit_margin
        gen_cls = ArmTargetGenerator
        gen_extra = {}
        if cfg.arm_smooth_omega > 0.0:  # X12 (D-077): jerk-limited reference
            gen_cls = SmoothedArmTargetGenerator
            gen_extra = dict(acc_scale=cfg.arm_smooth_acc_scale, omega=cfg.arm_smooth_omega)
        self.generator = gen_cls(
            lim[..., 0] + margin, lim[..., 1] - margin,
            [cfg.arm_max_velocity[n] for n in cfg.arm_joint_names],
            [cfg.arm_max_acceleration[n] for n in cfg.arm_joint_names],
            env.step_dt, segment_s=cfg.arm_segment_s, full_speed_prob=cfg.arm_full_speed_prob,
            hold_prob=cfg.arm_hold_prob, range_ramp=cfg.arm_ramp_target_range, **gen_extra)
        self.generator.reset(torch.arange(env.num_envs, device=self.device), robot.data.joint_pos.torch[:, self.arm_ids])
        # Gravity-compensation columns: num_base_dofs leading floating-base DoFs, then joints in order.
        self._arm_dof_cols = torch.as_tensor(self.arm_ids, device=self.device) + robot.num_base_dofs
        self._arm_effort_limit = robot.data.joint_effort_limits.torch[:, self.arm_ids]

    def process_actions(self, actions):
        super().process_actions(actions)
        self.generator.step(0.0 if self.cfg.arm_hold else min(ramp_intensity(self._env), self.cfg.arm_intensity_cap))

    def apply_actions(self):
        super().apply_actions()
        robot = self._asset
        robot.set_joint_position_target_index(target=self.generator.q, joint_ids=self.arm_ids)
        if self.cfg.arm_velocity_feedforward:
            robot.set_joint_velocity_target_index(target=self.generator.v, joint_ids=self.arm_ids)
        if self.cfg.arm_gravity_compensation:
            g = robot.data.gravity_compensation_forces.torch[:, self._arm_dof_cols]
            g = torch.maximum(torch.minimum(g, self._arm_effort_limit), -self._arm_effort_limit)
            robot.set_joint_effort_target_index(target=g, joint_ids=self.arm_ids)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        self.generator.reset(env_ids, self._asset.data.joint_pos.torch[env_ids][:, self.arm_ids])


@configclass
class ArmLegActionCfg(JointPositionActionCfg):
    class_type: type = ArmLegAction
    arm_joint_names: list[str] = ARM_JOINT_NAMES
    arm_max_velocity: dict[str, float] = {}
    arm_max_acceleration: dict[str, float] = {}
    arm_limit_margin: float = 0.05
    arm_segment_s: tuple[float, float] = (0.4, 2.5)
    arm_full_speed_prob: float = 0.5
    arm_hold_prob: float = 0.15
    arm_velocity_feedforward: bool = True
    arm_gravity_compensation: bool = True
    arm_ramp_target_range: bool = False
    """X5: the ramp intensity also scales the arm target range (from the reset pose), not only speed."""
    arm_smooth_omega: float = 0.0
    """X12 (D-077): > 0 wraps the generator in a critically damped 2nd-order filter at this natural frequency (rad/s); 0 = original."""
    arm_smooth_acc_scale: float = 0.5
    """X12: scale on the inner generator's acceleration limits when the smoothing is on."""
    arm_hold: bool = False
    arm_intensity_cap: float = 1.0
    """X6: upper bound on the arm generator intensity (speed and, with arm_ramp_target_range, target range)."""
    """X5 diagnostic: generator intensity 0 always, so the arm holds its reset pose while the pose command ramps."""


# ----- observations -----

def arm_joint_pos(env, asset_cfg: SceneEntityCfg):
    a = env.scene[asset_cfg.name]
    return a.data.joint_pos.torch[:, asset_cfg.joint_ids] - a.data.default_joint_pos.torch[:, asset_cfg.joint_ids]


def arm_joint_vel(env, asset_cfg: SceneEntityCfg):
    return env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids]


def arm_joint_target(env, asset_cfg: SceneEntityCfg, action_name: str = "joint_pos"):
    """Generator target sent to the arm this step (what the arm controller will track)."""
    a = env.scene[asset_cfg.name]
    term = env.action_manager.get_term(action_name)
    return term.generator.q - a.data.default_joint_pos.torch[:, term.arm_ids]


def ee_payload_mass(env, body_name: str = "x5_link6"):
    """Privileged (critic): added end-effector payload in kg."""
    return getattr(env, "_x5_payload_mass", torch.zeros(env.num_envs, device=env.device)).unsqueeze(-1)


# ----- rewards -----

def _pose_cmd(env, pose_command_name):
    return env.command_manager.get_term(pose_command_name)


def track_linear_yaw(env, command_name, variance=0.0625):
    """L1 ``track_linear`` in the gravity-aligned yaw frame, so commanded pitch does not leak into vx/vz."""
    d = env.scene["robot"].data
    v = quat_apply_inverse(yaw_quat(d.root_link_quat_w.torch), d.root_link_lin_vel_w.torch)
    c = env.command_manager.get_command(command_name)
    return torch.exp(-((c[:, :2] - v[:, :2]).square().sum(1) + 2 * v[:, 2].square()) / variance)


def track_angular_world(env, command_name, variance=0.5):
    """L1 ``track_angular`` with yaw rate about world z; body roll/pitch rates keep the .05 penalty."""
    d = env.scene["robot"].data
    c = env.command_manager.get_command(command_name)
    wz = d.root_link_ang_vel_w.torch[:, 2]
    wxy = d.root_link_ang_vel_b.torch[:, :2]
    return torch.exp(-((c[:, 2] - wz).square() + 0.05 * wxy.square().sum(1)) / variance)


def track_height(env, pose_command_name="base_pose", std=0.05):
    d = env.scene["robot"].data
    height = d.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return torch.exp(-((height - _pose_cmd(env, pose_command_name).pose[:, 0]) / std).square())


def track_tilt(env, pose_command_name="base_pose", std=0.1):
    return torch.exp(-(tilt_error(env, _pose_cmd(env, pose_command_name).pose) / std).square())


def _reference(env, pose_command_name, asset_cfg, use_ik):
    a = env.scene[asset_cfg.name]
    ref = _pose_cmd(env, pose_command_name).joint_pos_ref if use_ik else a.data.default_joint_pos.torch
    return a.data.joint_pos.torch[:, asset_cfg.joint_ids] - ref[:, asset_cfg.joint_ids]


def posture_ref(env, command_name, asset_cfg, pose_command_name="base_pose", use_ik=True):
    """mjlab ``posture`` about the commanded-pose IK reference instead of the default pose."""
    a = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    names = [a.joint_names[i] for i in ids] if not isinstance(ids, slice) else a.joint_names[ids]
    standing = torch.tensor([.05 if "hip" in n else .1 if "thigh" in n else .15 for n in names], device=env.device)
    walking = torch.tensor([.15 if "hip" in n else .35 if "thigh" in n else .5 for n in names], device=env.device)
    std = torch.where(active(env, command_name)[:, None], walking[None], standing[None])
    return torch.exp(-(_reference(env, pose_command_name, asset_cfg, use_ik) / std).square().mean(1))


def stand_still_ref(env, command_name, asset_cfg, pose_command_name="base_pose", use_ik=True):
    return _reference(env, pose_command_name, asset_cfg, use_ik).square().sum(1) * (~active(env, command_name))


def angular_momentum_subset(env, asset_cfg: SceneEntityCfg):
    """mjlab whole-body angular momentum over Go2 bodies only; the arm's own momentum is exogenous."""
    d = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    inertia = d.body_inertia.torch.reshape(env.num_envs, -1, 3, 3)[:, ids]
    h = centroidal_momentum(d.body_mass.torch[:, ids], d.body_com_pos_w.torch[:, ids], d.body_com_lin_vel_w.torch[:, ids],
                            d.body_com_ang_vel_w.torch[:, ids], inertia, d.body_link_quat_w.torch[:, ids])
    return h.square().sum(-1)


# ----- terminations -----

def fell(env, max_tilt_deg=70.0, min_height=0.12):
    """Geometric fall: base contact cannot be used once the arm can touch the base or the ground."""
    d = env.scene["robot"].data
    height = d.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return (-d.projected_gravity_b.torch[:, 2] < math.cos(math.radians(max_tilt_deg))) | (height < min_height)


# ----- events -----

def add_ee_payload(env, env_ids, mass_range=(0.0, 2.0), offset=(0.145, 0.0, 0.0), offset_range=0.03,
                   body_name="x5_link6"):
    """Startup: rigidly attach a point payload to the end effector (mass, COM and inertia updated together).

    The point sits at the gripper centre plus a uniform offset; inertia uses the parallel-axis theorem
    in the link frame (Newton stores body inertia about the COM in body axes).
    """
    robot = env.scene["robot"]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    body = robot.find_bodies(body_name)[0]
    n = len(env_ids)
    m0 = robot.data.body_mass.torch[env_ids][:, body[0]]
    c0 = robot.data.body_com_pose_b.torch[env_ids][:, body[0], :3]
    i0 = robot.data.body_inertia.torch[env_ids][:, body[0]].reshape(n, 3, 3)
    mp = mass_range[0] + torch.rand(n, device=env.device) * (mass_range[1] - mass_range[0])
    p = torch.tensor(offset, device=env.device) + (2 * torch.rand(n, 3, device=env.device) - 1) * offset_range
    m = m0 + mp
    c = (m0[:, None] * c0 + mp[:, None] * p) / m[:, None]
    eye = torch.eye(3, device=env.device)

    def shift(mass, d):
        return mass[:, None, None] * (d.square().sum(-1)[:, None, None] * eye - d[:, :, None] * d[:, None, :])

    inertia = i0 + shift(m0, c0 - c) + shift(mp, p - c)
    masses = robot.data.body_mass.torch.clone()
    masses[env_ids, body[0]] = m
    robot.set_masses_index(masses=masses[env_ids][:, body], body_ids=body, env_ids=env_ids)
    coms = robot.data.body_com_pose_b.torch.clone()
    coms[env_ids, body[0], :3] = c
    robot.set_coms_index(coms=coms[env_ids][:, body], body_ids=body, env_ids=env_ids)
    inertias = robot.data.body_inertia.torch.clone()
    inertias[env_ids, body[0]] = inertia.reshape(n, 9)
    robot.set_inertias_index(inertias=inertias[env_ids][:, body], body_ids=body, env_ids=env_ids)
    if not hasattr(env, "_x5_payload_mass"):
        env._x5_payload_mass = torch.zeros(env.num_envs, device=env.device)
    env._x5_payload_mass[env_ids] = mp


def randomize_arm_mount(env, env_ids, offset_range=(0.01, 0.01, 0.01), joint_name="x5_joint1"):
    """Startup: translate the arm about the measured mount (D-030) by U(-r, r) per axis, per env.

    MuJoCo-Warp folds the fixed ``arm_mount_joint`` into a welded body and only refreshes frames of
    real joints, so the offset is applied to the parent frame of ``x5_joint1``. Links 1-8 (3.0 kg)
    move; the 0.44 kg ``x5_base_link`` plate stays at the nominal mount. Mount rotation is identity.
    """
    import numpy as np
    import warp as wp
    from newton import ModelFlags
    from isaaclab_newton.physics import NewtonManager

    model = env.scene["robot"].root_view.model
    import re

    matches = [(i, label) for i, label in enumerate(model.joint_label) if label.split("/")[-1] == joint_name]
    assert len(matches) == env.num_envs, (len(matches), env.num_envs)
    env_of = [int(m.group(1)) if (m := re.search(r"env_(\d+)", label)) else n for n, (_, label) in enumerate(matches)]
    keys = [i for _, i in sorted(zip(env_of, (i for i, _ in matches)))]
    if not hasattr(env, "_x5_mount_nominal"):
        env._x5_mount_nominal = model.joint_X_p.numpy()[keys, :3].copy()
        env._x5_mount_offset = np.zeros((env.num_envs, 3), dtype=np.float32)
    ids = np.arange(env.num_envs) if env_ids is None or isinstance(env_ids, slice) else env_ids.cpu().numpy()
    r = np.asarray(offset_range, dtype=np.float32)
    env._x5_mount_offset[ids] = (2 * torch.rand(len(ids), 3).numpy() - 1) * r  # seeded torch RNG
    x_p = model.joint_X_p.numpy()
    x_p[np.asarray(keys)[ids], :3] = env._x5_mount_nominal[ids] + env._x5_mount_offset[ids]
    model.joint_X_p.assign(wp.array(x_p, dtype=model.joint_X_p.dtype, device=model.joint_X_p.device))
    NewtonManager._solver.notify_model_changed(ModelFlags.JOINT_PROPERTIES)
