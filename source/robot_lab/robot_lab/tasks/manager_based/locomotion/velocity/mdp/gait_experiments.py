"""Experimental ground-clearance and duration costs for flat Go2 locomotion."""

import torch


def _moving(env, command_name):
    command = env.command_manager.get_command(command_name)
    return torch.linalg.vector_norm(command, dim=1) > 0.1


def moving_foot_clearance(env, asset_cfg, command_name, target_clearance=0.05, foot_radius=0.022):
    """Penalize low moving feet, including feet moving while touching the plane.

    Uses foot-link center minus the URDF collision-sphere radius, on z=0 ground.
    World foot speed gates the cost: a stationary support foot is not asked to lift.
    """
    robot = env.scene[asset_cfg.name]
    height = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - foot_radius
    speed = torch.linalg.vector_norm(robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=-1)
    deficit = torch.clamp((target_clearance - height) / target_clearance, min=0.0, max=2.0)
    return (deficit.square() * torch.tanh(5.0 * speed)).sum(dim=1) * _moving(env, command_name)


def world_foot_slide(env, sensor_cfg, asset_cfg):
    """Tangential world velocity of feet in measured contact, on a fixed plane."""
    sensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=1) > 1.0
    speed = env.scene[asset_cfg.name].data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    return (speed * contact).sum(dim=1)


def moving_foot_clearance_linear(env, asset_cfg, command_name, target_clearance=0.04, foot_radius=0.022):
    """Absolute foot-bottom clearance error weighted by world horizontal speed.

    Adapt the mjlab reward form while retaining our foot-bottom height convention.
    Both insufficient and excessive clearance are penalized; stationary feet cost zero.
    """
    robot = env.scene[asset_cfg.name]
    height = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - foot_radius
    speed = robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    return ((height - target_clearance).abs() * speed).sum(dim=1) * _moving(env, command_name)


def step_duration_cost(env, sensor_cfg, command_name, nominal_period=0.4, swing_fraction=0.45):
    """Event cost for short/long swings and stances, without a clock observation.

    At touchdown, evaluate the completed swing and preceding completed stance.
    Multiply by completed cycle duration / step_dt to remove the incentive to
    collect fewer or more touchdown events for an otherwise identical error.
    The same duration target for all feet discourages diagonal-pair asymmetry.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    ids = sensor_cfg.body_ids
    touchdown = sensor.compute_first_contact(env.step_dt).torch[:, ids]
    air = sensor.data.last_air_time.torch[:, ids]
    stance = sensor.data.last_contact_time.torch[:, ids]
    command = env.command_manager.get_command(command_name)
    speed = command[:, :2].norm(dim=1)
    period = torch.clamp(nominal_period - 0.1 * (speed - 0.5), min=0.30, max=0.45)[:, None]
    error = ((air - swing_fraction * period) / (swing_fraction * period)).square()
    error += ((stance - (1 - swing_fraction) * period) / ((1 - swing_fraction) * period)).square()
    cost = (touchdown * (air + stance).clamp(max=1.0) / env.step_dt * error.clamp(max=4.0)).sum(dim=1)
    return cost * _moving(env, command_name)
