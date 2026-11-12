"""X0 smoke for the vel-pose-track v3 Go2-X5 tasks: build, step, and report wiring facts as JSON.

No training. Example (CPU, 8 envs, ramp disabled so the arm moves at full speed):
    python scripts/tests/smoke_x5_pose.py --task RobotLab-Isaac-Velocity-Flat-Unitree-Go2X5-Pose-v0 \
        --num_envs 8 --steps 250 --output smoke.json --device cpu --viz none physics=newton_mjwarp \
        env.x5_ramp_updates=0
"""

import argparse
import contextlib
import json
import sys

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.utils import validate  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import robot_lab.tasks  # noqa: F401, E402  # isort: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--output", required=True)
    parser.add_argument("--random_actions", action="store_true")
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args, hydra_args = setup_preset_cli(parser, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args
    torch.manual_seed(42)
    env_cfg, _ = resolve_task_config(args.task, "")
    env_cfg.scene.num_envs = args.num_envs
    if args.device is not None:
        env_cfg.sim.device = args.device
    args.device = env_cfg.sim.device
    validate(env_cfg)

    report = {"task": args.task, "device": str(env_cfg.sim.device)}
    try:
        run(env_cfg, args, report)
    except BaseException:
        import traceback

        report["error"] = traceback.format_exc()
        print(report["error"], flush=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("joint_names", "body_names", "pose_commands")},
                     indent=1), flush=True)


def run(env_cfg, args, report):
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(env.close)
        u = env.unwrapped
        robot = u.scene["robot"]
        obs, _ = env.reset()
        act = u.action_manager.get_term("joint_pos")
        pose = u.command_manager.get_term("base_pose")
        report["joint_names"] = robot.joint_names
        report["body_names"] = robot.body_names
        report["policy_obs_dim"] = int(obs["policy"].shape[-1])
        report["critic_obs_dim"] = int(obs["critic"].shape[-1])
        report["policy_terms"] = {
            n: list(s) for n, s in zip(u.observation_manager.active_terms["policy"],
                                       u.observation_manager.group_obs_term_dim["policy"])
        }
        report["action_dim"] = int(env.action_space.shape[-1])
        report["leg_action_joints"] = [robot.joint_names[i] for i in act._joint_ids]
        report["arm_joints"] = [robot.joint_names[i] for i in act.arm_ids]
        report["total_mass_kg"] = robot.data.body_mass.torch.sum(-1).tolist()
        report["payload_kg"] = u._x5_payload_mass.tolist()
        report["arm_effort_limits"] = robot.data.joint_effort_limits.torch[0, act.arm_ids].tolist()
        report["arm_vel_limits"] = robot.data.joint_vel_limits.torch[0, act.arm_ids].tolist()
        report["arm_stiffness"] = robot.data.joint_stiffness.torch[0, act.arm_ids].tolist()
        report["arm_damping"] = robot.data.joint_damping.torch[0, act.arm_ids].tolist()
        report["nominal_height"] = pose.nominal_height
        report["pose_commands"] = pose.pose.tolist()
        if hasattr(u, "_x5_mount_offset"):
            from isaaclab.utils.math import quat_apply_inverse

            d = robot.data
            link1 = robot.find_bodies("x5_link1")[0][0]
            rel = quat_apply_inverse(d.root_link_quat_w.torch, d.body_link_pos_w.torch[:, link1] - d.root_link_pos_w.torch)
            expected = torch.tensor([0.07307, -0.00033, 0.09359 + 0.0605], device=u.device) + torch.as_tensor(
                u._x5_mount_offset, device=u.device)
            report["mount_offset_mm"] = (torch.as_tensor(u._x5_mount_offset) * 1000).tolist()
            report["mount_check_max_err_mm"] = float((rel - expected).abs().max() * 1000)
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)

        try:
            _step(env, u, robot, act, args, report)
        except BaseException:
            import traceback

            report["error"] = traceback.format_exc()
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(json.dumps({k: v for k, v in report.items() if k not in ("joint_names", "body_names", "pose_commands")},
                         indent=1), flush=True)


def _step(env, u, robot, act, args, report):
    n_act = env.action_space.shape[-1]
    arm_v_max = torch.zeros(len(act.arm_ids), device=u.device)
    track_err_max = torch.zeros(len(act.arm_ids), device=u.device)
    heights, tilts, dones, rewards, speeds, errors = [], [], 0, [], [], []
    vlim = robot.data.joint_vel_limits.torch[:, act.arm_ids]
    sensor = u.scene["contact_forces"]
    arm_bodies = sensor.find_bodies("x5_.*")[0]
    arm_contact = []
    finite = True
    for _ in range(args.steps):
        a = torch.zeros(u.num_envs, n_act, device=u.device)
        if args.random_actions:
            a = 0.3 * (2 * torch.rand_like(a) - 1)
        with torch.inference_mode():
            obs, rew, term, trunc, _ = env.step(a)
        qd = robot.data.joint_vel.torch[:, act.arm_ids]
        arm_v_max = torch.maximum(arm_v_max, qd.abs().amax(0))
        err = (robot.data.joint_pos.torch[:, act.arm_ids] - act.generator.q).abs().amax(0)
        track_err_max = torch.maximum(track_err_max, err)
        speeds.append((qd.abs() / vlim).detach().clone())
        forces = sensor.data.net_forces_w.torch[:, arm_bodies].norm(dim=-1)
        arm_contact.append((forces > 1.0).any(-1).float().mean().item())
        errors.append((robot.data.joint_pos.torch[:, act.arm_ids] - act.generator.q).detach().clone())
        heights.append(float((robot.data.root_pos_w.torch[:, 2] - u.scene.env_origins[:, 2]).mean()))
        tilts.append(float(torch.rad2deg(torch.acos((-robot.data.projected_gravity_b.torch[:, 2]).clamp(-1, 1))).max()))
        dones += int((term | trunc).sum())
        rewards.append(float(rew.mean()))
        finite &= bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()
                       and torch.isfinite(rew).all())
    report["steps"] = args.steps
    report["all_finite"] = finite
    report["arm_speed_max_radps"] = arm_v_max.tolist()
    report["arm_tracking_error_max_rad"] = track_err_max.tolist()
    ratio = torch.stack(speeds).flatten(0, 1)  # samples x 6, |qd| / velocity limit
    err = torch.stack(errors).flatten(0, 1)
    report["arm_speed_ratio_p99"] = torch.quantile(ratio, 0.99, dim=0).tolist()
    report["arm_frac_over_1p1_limit"] = (ratio > 1.1).float().mean(0).tolist()
    report["arm_tracking_error_rms_rad"] = err.square().mean(0).sqrt().tolist()
    report["arm_contact_fraction"] = sum(arm_contact) / len(arm_contact)
    report["arm_contact_bodies"] = [sensor.body_names[i] for i in arm_bodies]
    report["base_height_mean_first_last"] = [heights[0], heights[-1]]
    report["max_tilt_deg"] = max(tilts)
    report["terminations_or_truncations"] = dones
    report["reward_mean_first_last"] = [rewards[0], rewards[-1]]
    report["reward_terms"] = list(u.reward_manager.active_terms)
    report["episode_reward_terms_finite"] = all(
        bool(torch.isfinite(v).all()) for v in u.reward_manager._episode_sums.values())


if __name__ == "__main__":
    main()
