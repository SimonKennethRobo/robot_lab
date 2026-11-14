"""Speed-independent swing clearance cost (R12 gait batch, D-033).

The mjlab clearance cost scales |h - target| by horizontal foot speed, so slow lateral steps and
in-place yaw barely pay for dragging. This term charges every swinging foot for its height deficit.
"""
import torch
from isaaclab.managers import ManagerTermBase

from .mjlab_style import active


def swing_clearance_deficit(env, command_name, asset_cfg, sensor_cfg, target_height=0.10):
    """Sum over feet of max(0, target - foot height) while the foot is in the air and a command is active."""
    a = env.scene[asset_cfg.name]
    s = env.scene.sensors[sensor_cfg.name]
    height = a.data.body_link_pos_w.torch[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]
    swing = s.data.current_air_time.torch[:, sensor_cfg.body_ids] > 0
    return ((target_height - height).clamp_min(0.0) * swing).sum(1) * active(env, command_name)


class SwingPeakTouchdownBonus(ManagerTermBase):
    """R15A (X-014 reopen): positive bonus paid once per touchdown, scaled by that swing's peak lift.

    Per foot: at lift-off record the foot height and start a running peak; at touchdown pay
    clamp((peak - liftoff_height) / target_lift, 0, 1) if the swing lasted >= min_air_time.
    The bonus is gated by an active command. Nothing is charged per tick, so stepping is never made costly
    (unlike R12GB), and short shuffling swings (< min_air_time) earn nothing (no cadence farming).
    Height is relative to the lift-off height, so it does not depend on the foot collision radius.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        self.asset = env.scene[p["asset_cfg"].name]
        self.sensor = env.scene.sensors[p["sensor_cfg"].name]
        self.foot_ids = self.asset.find_bodies(p["asset_cfg"].body_names)[0]
        self.sensor_ids = self.sensor.find_bodies(p["sensor_cfg"].body_names)[0]
        assert len(self.foot_ids) == len(self.sensor_ids) == 4
        n = env.num_envs
        self.peak = torch.zeros(n, 4, device=env.device)
        self.lift = torch.zeros(n, 4, device=env.device)
        self.armed = torch.zeros(n, 4, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.peak[env_ids] = 0.0
        self.lift[env_ids] = 0.0
        self.armed[env_ids] = False

    def __call__(self, env, command_name, asset_cfg, sensor_cfg, target_lift=0.05, min_air_time=0.2, peaked=False):
        z = self.asset.data.body_link_pos_w.torch[:, self.foot_ids, 2]
        t = lambda x: x.torch if hasattr(x, "torch") else x  # noqa: E731
        first_air = t(self.sensor.compute_first_air(env.step_dt))[:, self.sensor_ids] > 0
        first_contact = t(self.sensor.compute_first_contact(env.step_dt))[:, self.sensor_ids] > 0
        in_air = t(self.sensor.data.current_air_time)[:, self.sensor_ids] > 0
        last_air = t(self.sensor.data.last_air_time)[:, self.sensor_ids]
        # touchdown: pay for the swing that just ended (only swings whose lift-off we observed)
        lift = ((self.peak - self.lift) / target_lift).clamp(0.0, 1.0)
        if peaked:  # R19A (X-018 reopen): triangle peaked at target_lift; overshoot by target_lift or more pays 0
            lift = (1.0 - ((self.peak - self.lift) / target_lift - 1.0).abs()).clamp(0.0, 1.0)
        pay = first_contact & self.armed & (last_air >= min_air_time)
        reward = (lift * pay).sum(1) * active(env, command_name)
        self.armed &= ~first_contact
        # lift-off: start a new swing
        self.lift = torch.where(first_air, z, self.lift)
        self.peak = torch.where(first_air, z, self.peak)
        self.armed |= first_air
        self.peak = torch.where(in_air, torch.maximum(self.peak, z), self.peak)
        return reward
