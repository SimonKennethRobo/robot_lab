"""Speed-independent swing clearance cost (R12 gait batch, D-033).

The mjlab clearance cost scales |h - target| by horizontal foot speed, so slow lateral steps and
in-place yaw barely pay for dragging. This term charges every swinging foot for its height deficit.
"""
import torch

from .mjlab_style import active


def swing_clearance_deficit(env, command_name, asset_cfg, sensor_cfg, target_height=0.10):
    """Sum over feet of max(0, target - foot height) while the foot is in the air and a command is active."""
    a = env.scene[asset_cfg.name]
    s = env.scene.sensors[sensor_cfg.name]
    height = a.data.body_link_pos_w.torch[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]
    swing = s.data.current_air_time.torch[:, sensor_cfg.body_ids] > 0
    return ((target_height - height).clamp_min(0.0) * swing).sum(1) * active(env, command_name)
