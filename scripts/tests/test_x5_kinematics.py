"""CPU tests for the vel-pose-track v3 Go2-X5 kinematics, pose sampling and arm generator.

Run with any Python that has torch (no Isaac Lab needed):
    python -m unittest scripts/tests/test_x5_kinematics.py -v
"""

import importlib.util
import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "source/robot_lab/robot_lab"
URDF = PKG / "assets/data/Robots/unitree/go2_x5_description/urdf/go2_x5.urdf"
_spec = importlib.util.spec_from_file_location(
    "x5_kinematics", PKG / "tasks/manager_based/locomotion/velocity/mdp/x5_kinematics.py"
)
k = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(k)

# L1 default leg pose (mjlab_style_env_cfg.py): R hip .1, L hip -.1, thigh .9, calf -1.8; LEG_ORDER FR FL RR RL.
DEFAULT = torch.tensor([[0.1, 0.9, -1.8], [-0.1, 0.9, -1.8], [0.1, 0.9, -1.8], [-0.1, 0.9, -1.8]], dtype=torch.float64)
# Agreed arm limits (D-026): vel = teleop max x1.2 (j1/j5/j6 raised to 5.0), acc = teleop 0.05 s window max x1.2.
ARM_VEL = [5.0, 5.76, 7.092, 6.456, 5.0, 5.0]
ARM_ACC = [29.64, 74.4, 89.64, 105.6, 35.4, 30.12]
ARM_LIMITS = [(-2.87, 3.14), (0.0, 3.66), (0.0, 3.14), (-1.57, 1.57), (-1.57, 1.57), (-1.57, 1.57)]


def _rot(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis
    return torch.tensor([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                         [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                         [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]], dtype=torch.float64)


def urdf_foot(leg, q):
    """Independent FK straight from the URDF joint chain (legs have zero rpy)."""
    joints = {j.get("name"): j for j in ET.parse(URDF).getroot().findall("joint")}
    pos, rot = torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)
    for name, angle in ((f"{leg}_hip_joint", q[0]), (f"{leg}_thigh_joint", q[1]), (f"{leg}_calf_joint", q[2]),
                        (f"{leg}_foot_joint", None)):
        j = joints[name]
        xyz = torch.tensor([float(v) for v in j.find("origin").get("xyz").split()], dtype=torch.float64)
        assert j.find("origin").get("rpy") in (None, "0 0 0")
        pos = pos + rot @ xyz
        if angle is not None:
            axis = [float(v) for v in j.find("axis").get("xyz").split()]
            rot = rot @ _rot(axis, float(angle))
    return pos


class TestLegKinematics(unittest.TestCase):
    def test_fk_matches_urdf_chain(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(50):
            q = DEFAULT + (torch.rand(4, 3, generator=g, dtype=torch.float64) - 0.5) * 0.8
            feet = k.leg_fk(q)
            for i, leg in enumerate(k.LEG_ORDER):
                torch.testing.assert_close(feet[i], urdf_foot(leg, q[i]), atol=1e-9, rtol=0)

    def test_ik_inverts_fk(self):
        g = torch.Generator().manual_seed(1)
        q = DEFAULT + (torch.rand(512, 4, 3, generator=g, dtype=torch.float64) - 0.5) * 0.6
        q_ik, ok = k.leg_ik(k.leg_fk(q))
        self.assertTrue(ok.all())
        torch.testing.assert_close(q_ik, q, atol=1e-7, rtol=0)

    def test_nominal_pose_reproduces_default(self):
        stance, h0 = k.nominal_stance(DEFAULT)
        self.assertAlmostEqual(h0, 0.2950, places=3)  # L1 hip abduction raises the base
        q_ref, ok = k.pose_reference(torch.tensor([[h0, 0.0, 0.0]], dtype=torch.float64), stance)
        self.assertTrue(ok.all())
        torch.testing.assert_close(q_ref.reshape(4, 3), DEFAULT, atol=1e-7, rtol=0)

    def test_reference_feet_on_ground_under_stance(self):
        stance, h0 = k.nominal_stance(DEFAULT)
        pose = torch.tensor([[0.30, 0.15, -0.3], [0.27, -0.1, 0.35], [0.33, 0.0, 0.2]], dtype=torch.float64)
        q_ref, ok = k.pose_reference(pose, stance)
        self.assertTrue(ok.all())
        rot = k.rotation_roll_pitch(pose[:, 1], pose[:, 2])
        feet_world = k.leg_fk(q_ref.reshape(-1, 4, 3)) @ rot.transpose(-1, -2)
        torch.testing.assert_close(feet_world[..., :2], stance[None, :, :2].expand(3, 4, 2), atol=1e-7, rtol=0)
        torch.testing.assert_close(feet_world[..., 2], -(pose[:, :1] - k.FOOT_RADIUS).expand(3, 4), atol=1e-7, rtol=0)

    def test_rotation_matches_isaaclab_convention(self):
        # quat_from_euler_xyz(r, p, 0) = qy(p) * qx(r): rotating x-axis by pitch tips it downward (z<0 for p>0).
        rot = k.rotation_roll_pitch(torch.tensor([0.0]), torch.tensor([0.3]))[0]
        self.assertLess(rot[2, 0].item(), 0.0)
        rot = k.rotation_roll_pitch(torch.tensor([0.3]), torch.tensor([0.0]))[0]
        self.assertGreater(rot[2, 1].item(), 0.0)


class TestPoseSampling(unittest.TestCase):
    def test_full_range_samples_become_feasible(self):
        stance, h0 = k.nominal_stance(DEFAULT)
        nominal = torch.tensor([h0, 0.0, 0.0], dtype=torch.float64)
        g = torch.Generator().manual_seed(2)
        lo = torch.tensor([0.22, -0.2, -0.4], dtype=torch.float64)
        hi = torch.tensor([0.36, 0.2, 0.4], dtype=torch.float64)
        raw = lo + torch.rand(20000, 3, generator=g, dtype=torch.float64) * (hi - lo)
        _, raw_ok = k.pose_reference(raw, stance)
        pose = k.make_feasible(raw, nominal, stance)
        _, ok = k.pose_reference(pose, stance)
        self.assertTrue(ok.all())
        changed = (pose != raw).any(-1).double().mean().item()
        print(f"\n[pose] raw feasible {raw_ok.double().mean():.3f}; shrunk {changed:.3f}; "
              f"|pitch|>=0.35 kept {(pose[:, 2].abs() >= 0.35).double().mean():.3f} "
              f"(uniform {(raw[:, 2].abs() >= 0.35).double().mean():.3f})")
        # extremes must stay reachable somewhere in the set
        self.assertGreater((pose[:, 2].abs() >= 0.35).double().mean().item(), 0.02)


class TestArmGenerator(unittest.TestCase):
    def setUp(self):
        n, m = 4096, 0.05
        lim = torch.tensor(ARM_LIMITS)
        self.lower = (lim[:, 0] + m).expand(n, 6).clone()
        self.upper = (lim[:, 1] - m).expand(n, 6).clone()
        self.gen = k.ArmTargetGenerator(self.lower, self.upper, ARM_VEL, ARM_ACC, 0.02)
        torch.manual_seed(3)
        self.gen.reset(torch.arange(n), torch.zeros(n, 6))

    def test_limits_and_exposure(self):
        vmax, amax = torch.tensor(ARM_VEL), torch.tensor(ARM_ACC)
        v_prev = self.gen.v.clone()
        speeds = []
        for _ in range(1000):  # 20 s
            q = self.gen.step(1.0)
            self.assertTrue(((q >= self.lower - 1e-6) & (q <= self.upper + 1e-6)).all())
            self.assertTrue((self.gen.v.abs() <= vmax + 1e-4).all())
            # clamping at a joint limit can only reduce |v|, so acceleration stays bounded too
            acc = (self.gen.v - v_prev).abs() / 0.02
            self.assertTrue((acc <= amax * 1.0001 + 1e-3).all(), acc.max(0).values)
            v_prev = self.gen.v.clone()
            speeds.append((self.gen.v.abs() / vmax).clone())
        ratio = torch.stack(speeds)  # T, N, 6
        any_joint = ratio.amax(-1)
        frac90 = (any_joint > 0.9).float().mean().item()
        per_joint = (ratio > 0.9).float().mean((0, 1))
        print(f"\n[arm] any joint >0.9 vmax: {frac90:.3f}; per joint {[round(x, 3) for x in per_joint.tolist()]}")
        # vel-pose-v2 generator at its defaults measured 0.006 on this statistic (D-026 analysis)
        self.assertGreater(frac90, 0.10)

    def test_zero_intensity_holds(self):
        q0 = self.gen.q.clone()
        for _ in range(50):
            self.gen.step(0.0)
        torch.testing.assert_close(self.gen.q, q0)


if __name__ == "__main__":
    unittest.main()
