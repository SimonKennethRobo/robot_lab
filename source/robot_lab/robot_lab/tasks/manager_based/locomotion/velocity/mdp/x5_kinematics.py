"""Pure-torch Go2 leg kinematics, feasible body-pose sampling and the X5 arm target generator.

No Isaac Lab imports: unit-tested by scripts/tests/test_x5_kinematics.py.
"""

from __future__ import annotations

import torch

# ---------------------------------------------------------------------------------------------
# Go2 leg kinematics (go2_x5.urdf; the Go2 part is identical to go2_description.urdf on main)
# ---------------------------------------------------------------------------------------------

LEG_ORDER = ("FR", "FL", "RR", "RL")
LEG_JOINT_NAMES = [f"{leg}_{part}_joint" for leg in LEG_ORDER for part in ("hip", "thigh", "calf")]
ARM_JOINT_NAMES = [f"x5_joint{i}" for i in range(1, 7)]
HIP_ORIGIN = ((0.1934, -0.0465), (0.1934, 0.0465), (-0.1934, -0.0465), (-0.1934, 0.0465))
SIDE = (-1.0, 1.0, -1.0, 1.0)  # +1 left, -1 right
THIGH_OFFSET = 0.0955
LINK = 0.213  # thigh and calf lengths are equal
FOOT_RADIUS = 0.022
# URDF hard limits; feasibility uses Isaac Lab's soft factor 0.9 about the range centre.
LEG_LIMITS = ((-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776))
SOFT_FACTOR = 0.9
REACH = (0.14, 0.40)  # hip-sagittal foot distance kept away from fold and full extension


def _soft_limits(device, dtype=torch.float32):
    lim = torch.tensor(LEG_LIMITS, device=device, dtype=dtype)
    mid, half = lim.mean(-1), 0.5 * (lim[:, 1] - lim[:, 0])
    return mid - SOFT_FACTOR * half, mid + SOFT_FACTOR * half


def _leg_constants(device, dtype=torch.float32):
    hip = torch.tensor([[x, y, 0.0] for x, y in HIP_ORIGIN], device=device, dtype=dtype)
    l1 = torch.tensor(SIDE, device=device, dtype=dtype) * THIGH_OFFSET
    return hip, l1


def leg_fk(q: torch.Tensor) -> torch.Tensor:
    """Foot centres in the base frame. ``q``: (..., 4, 3) hip/thigh/calf in LEG_ORDER."""
    hip, l1 = _leg_constants(q.device, q.dtype)
    q1, q2, q3 = q.unbind(-1)
    x = -LINK * torch.sin(q2) - LINK * torch.sin(q2 + q3)
    zs = -LINK * torch.cos(q2) - LINK * torch.cos(q2 + q3)
    y = l1 * torch.cos(q1) - zs * torch.sin(q1)
    z = l1 * torch.sin(q1) + zs * torch.cos(q1)
    return hip + torch.stack((x, y, z), dim=-1)


def leg_ik(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Knee-backward analytic IK. ``p``: (..., 4, 3) foot centres in the base frame.

    Returns joint angles (..., 4, 3) and a feasibility mask (..., 4) covering reach and soft limits.
    """
    hip, l1 = _leg_constants(p.device, p.dtype)
    px, py, pz = (p - hip).unbind(-1)
    d2 = py.square() + pz.square()
    side_ok = d2 > l1.square() + 1e-6
    L = torch.sqrt((d2 - l1.square()).clamp_min(1e-6))
    q1 = torch.atan2(pz, py) - torch.atan2(-L, l1)
    q1 = torch.atan2(torch.sin(q1), torch.cos(q1))
    r = torch.sqrt(px.square() + L.square())
    c3 = ((r.square() - 2 * LINK**2) / (2 * LINK**2)).clamp(-1.0, 1.0)
    q3 = -torch.acos(c3)
    q2 = torch.atan2(-px, L) - torch.atan2(LINK * torch.sin(q3), LINK + LINK * torch.cos(q3))
    q = torch.stack((q1, q2, q3), dim=-1)
    lo, hi = _soft_limits(p.device, p.dtype)
    feasible = side_ok & (r >= REACH[0]) & (r <= REACH[1]) & ((q >= lo) & (q <= hi)).all(-1)
    return q, feasible


def rotation_roll_pitch(roll: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """R = Ry(pitch) @ Rx(roll), i.e. isaaclab ``quat_from_euler_xyz(roll, pitch, 0)``."""
    cr, sr, cp, sp = torch.cos(roll), torch.sin(roll), torch.cos(pitch), torch.sin(pitch)
    zero, one = torch.zeros_like(roll), torch.ones_like(roll)
    rx = torch.stack((one, zero, zero, zero, cr, -sr, zero, sr, cr), -1).reshape(*roll.shape, 3, 3)
    ry = torch.stack((cp, zero, sp, zero, one, zero, -sp, zero, cp), -1).reshape(*roll.shape, 3, 3)
    return ry @ rx


def nominal_stance(default_leg_q: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Level-body foot positions of the default pose (4, 3) and the matching base height."""
    feet = leg_fk(default_leg_q.reshape(4, 3))
    height = float(-feet[:, 2].mean() + FOOT_RADIUS)
    return feet, height


def pose_reference(pose: torch.Tensor, stance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """IK reference legs (N, 12, LEG_ORDER) for ``pose`` = (N, 3) [height, roll, pitch].

    Feet keep the default horizontal stance in the yaw frame and touch flat ground.
    """
    feet = stance[None].expand(pose.shape[0], 4, 3).clone()
    feet[..., 2] = -(pose[:, 0:1] - FOOT_RADIUS)
    rot = rotation_roll_pitch(pose[:, 1], pose[:, 2])
    feet_base = feet @ rot  # row-vector form of R^T p
    q, feasible = leg_ik(feet_base)
    return q.reshape(-1, 12), feasible.all(-1)


def make_feasible(pose: torch.Tensor, nominal: torch.Tensor, stance: torch.Tensor, shrink=0.75, iters=8):
    """Shrink infeasible samples toward the nominal pose until every leg has an IK solution."""
    pose = pose.clone()
    for _ in range(iters):
        _, ok = pose_reference(pose, stance)
        if ok.all():
            break
        pose[~ok] = nominal + shrink * (pose[~ok] - nominal)
    _, ok = pose_reference(pose, stance)
    pose[~ok] = nominal
    return pose


class ArmTargetGenerator:
    """Per-joint time-optimal moves between random targets under velocity/acceleration limits.

    Each segment draws a uniform workspace target (or holds) and a speed scale; with
    ``full_speed_prob`` the scale is 1 so joints actually reach their velocity limits.
    """

    def __init__(self, lower, upper, max_vel, max_acc, dt, segment_s=(0.4, 2.5), full_speed_prob=0.5,
                 hold_prob=0.15, min_speed=0.2, range_ramp=False):
        # range_ramp (X5): intensity also scales the target range, interpolating from the env's reset
        # pose toward the uniform workspace sample (0 holds the reset pose, 1 is the full workspace).
        self.lower, self.upper, self.dt = lower, upper, dt
        self.max_vel = torch.as_tensor(max_vel, device=lower.device, dtype=lower.dtype)
        self.max_acc = torch.as_tensor(max_acc, device=lower.device, dtype=lower.dtype)
        self.segment_s, self.full_speed_prob, self.hold_prob, self.min_speed = (
            segment_s, full_speed_prob, hold_prob, min_speed)
        n = lower.shape[0]
        self.q = 0.5 * (lower + upper)
        self.v = torch.zeros_like(self.q)
        self.target = self.q.clone()
        self.range_ramp = range_ramp
        self.home = self.q.clone()
        self.speed = torch.ones(n, 1, device=lower.device)
        self.timer = torch.zeros(n, device=lower.device)

    def reset(self, ids, q):
        self.q[ids] = q.clamp(self.lower[ids], self.upper[ids])
        self.v[ids] = 0.0
        self.target[ids] = self.q[ids]
        self.home[ids] = self.q[ids]
        self.timer[ids] = 0.0

    def _resample(self, ids, intensity: float = 1.0):
        n = len(ids)
        dev = self.q.device
        lo, hi = self.lower[ids], self.upper[ids]
        target = lo + torch.rand(n, lo.shape[1], device=dev) * (hi - lo)
        if self.range_ramp:
            home = self.home[ids]
            target = home + min(max(intensity, 0.0), 1.0) * (target - home)
        hold = torch.rand(n, 1, device=dev) < self.hold_prob
        self.target[ids] = torch.where(hold, self.q[ids], target)
        full = torch.rand(n, 1, device=dev) < self.full_speed_prob
        self.speed[ids] = torch.where(full, 1.0, self.min_speed + (1 - self.min_speed) * torch.rand(n, 1, device=dev))
        self.timer[ids] = self.segment_s[0] + (self.segment_s[1] - self.segment_s[0]) * torch.rand(n, device=dev)

    def step(self, intensity: float) -> torch.Tensor:
        self.timer -= self.dt
        due = (self.timer <= 0).nonzero(as_tuple=False).flatten()
        if due.numel():
            self._resample(due, intensity)
        v_lim = self.max_vel * self.speed * intensity
        a_lim = self.max_acc * max(intensity, 0.05)
        error = self.target - self.q
        # Discrete-time braking speed: stop exactly at the target, so joints never overshoot into a limit.
        a_dt = a_lim * self.dt
        brake = torch.sqrt(a_dt.square() + 2 * a_lim * error.abs()) - a_dt
        v_des = torch.sign(error) * torch.minimum(v_lim, brake)
        self.v += (v_des - self.v).clamp(-a_lim * self.dt, a_lim * self.dt)
        q = (self.q + self.v * self.dt).clamp(self.lower, self.upper)
        self.v = (q - self.q) / self.dt
        self.q = q
        return self.q


class SmoothedArmTargetGenerator(ArmTargetGenerator):
    """X12 (D-077): the time-optimal generator (accelerations scaled by ``acc_scale``) followed by a critically damped
    second-order filter (natural frequency ``omega`` rad/s). ``q`` and ``v`` are the filtered reference the arm drive
    sees; the inner generator keeps its own state in ``q_raw``/``v_raw``. Acceleration is continuous and jerk bounded;
    cost: a tracking lag of about 2/omega seconds."""

    def __init__(self, lower, upper, max_vel, max_acc, dt, acc_scale: float = 0.5, omega: float = 12.0, **kw):
        super().__init__(lower, upper, max_vel, [a * acc_scale for a in max_acc], dt, **kw)
        self.omega = omega
        self.q_raw, self.v_raw = self.q.clone(), self.v.clone()
        self.q_f, self.v_f = self.q.clone(), torch.zeros_like(self.q)

    def reset(self, ids, q):
        super().reset(ids, q)  # sets self.q/v (filtered state tensors are replaced below)
        self.q_raw[ids] = self.q[ids]
        self.v_raw[ids] = 0.0
        self.q_f[ids] = self.q[ids]
        self.v_f[ids] = 0.0
        self.q, self.v = self.q_f, self.v_f

    def step(self, intensity: float) -> torch.Tensor:
        self.q, self.v = self.q_raw, self.v_raw
        raw = super().step(intensity)
        self.q_raw, self.v_raw = self.q, self.v
        acc = self.omega * self.omega * (raw - self.q_f) - 2 * self.omega * self.v_f
        self.v_f = self.v_f + acc * self.dt
        self.q_f = (self.q_f + self.v_f * self.dt).clamp(self.lower, self.upper)
        self.q, self.v = self.q_f, self.v_f
        return self.q
