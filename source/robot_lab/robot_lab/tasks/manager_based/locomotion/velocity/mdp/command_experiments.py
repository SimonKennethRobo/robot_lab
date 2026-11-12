"""Optional command coverage experiments for the isolated Go2 gait tasks."""

import json
from pathlib import Path

import torch

from isaaclab.utils import configclass

from .commands import UniformThresholdVelocityCommand, UniformThresholdVelocityCommandCfg


class GaitVelocityCommand(UniformThresholdVelocityCommand):
    """Mix axis-aligned commands into the existing continuous command sampler.

    Fractions select mutually exclusive modes at each resampling. Forward and
    lateral modes request zero yaw, including when general commands use heading
    feedback. Pure-yaw mode retains the configured heading/direct-rate behavior.
    Zero fractions preserve the parent sampler without extra random draws.
    """

    def _resample_command(self, env_ids):
        if env_ids is None:
            env_ids = slice(None)
        super()._resample_command(env_ids)
        fractions = (self.cfg.forward_fraction, self.cfg.lateral_fraction, self.cfg.yaw_fraction)
        assert all(0.0 <= fraction <= 1.0 for fraction in fractions)
        assert sum(fractions) <= 1.0
        ids = env_ids if isinstance(env_ids, torch.Tensor) else torch.arange(self.num_envs, device=self.device)[env_ids]
        first_sample = not getattr(self, "_sampling_receipt_written", False)
        counts = {"forward": 0, "lateral": 0, "yaw": 0, "general": len(ids)}
        if sum(fractions) > 0.0:
            samples = torch.rand(len(ids), device=self.device)
            forward = samples < fractions[0]
            lateral = (samples >= fractions[0]) & (samples < sum(fractions[:2]))
            yaw = (samples >= sum(fractions[:2])) & (samples < sum(fractions))
            forward_ids, lateral_ids, yaw_ids = ids[forward], ids[lateral], ids[yaw]
            self.vel_command_b[forward_ids, 1:] = 0.0
            self.vel_command_b[lateral_ids, 0] = 0.0
            self.vel_command_b[lateral_ids, 2] = 0.0
            self.vel_command_b[yaw_ids, :2] = 0.0
            # Otherwise the parent heading controller would recreate a yaw
            # command for a requested pure translation on its next update.
            translation_ids = ids[forward | lateral]
            if self.cfg.heading_command:
                self.is_heading_env[translation_ids] = False
            if first_sample:
                if self.cfg.heading_command:
                    assert not self.is_heading_env[translation_ids].any()
                assert torch.all(self.vel_command_b[forward_ids, 1:] == 0.0)
                assert torch.all(self.vel_command_b[lateral_ids, 0] == 0.0)
                assert torch.all(self.vel_command_b[lateral_ids, 2] == 0.0)
                assert torch.all(self.vel_command_b[yaw_ids, :2] == 0.0)
                counts = {"forward": int(forward.sum()), "lateral": int(lateral.sum()),
                          "yaw": int(yaw.sum()), "general": int((~(forward | lateral | yaw)).sum())}
        if first_sample:
            zero_xy = torch.linalg.vector_norm(self.vel_command_b[ids, :2], dim=1) == 0.0
            standing = self.is_standing_env[ids]
            receipt = {
                "implementation": "GaitVelocityCommand: parent sampler plus mutually exclusive axis modes",
                "heading_command": self.cfg.heading_command,
                "rel_heading_envs": self.cfg.rel_heading_envs,
                "fractions": dict(zip(("forward", "lateral", "yaw"), fractions)),
                "resample_envs": len(ids), "sampled_mode_counts": counts,
                "standing_envs": int(standing.sum()),
                "zero_xy_nonstanding_envs": int((zero_xy & ~standing).sum()),
                "zero_fraction_extra_random_draws": False,
                "boundary": "First resample mode counts; zero-xy includes parent's 0.2 threshold. Heading yaw evolves afterward.",
            }
            Path("command_sampling_receipt.json").write_text(json.dumps(receipt, indent=2))
            self._sampling_receipt_written = True


@configclass
class GaitVelocityCommandCfg(UniformThresholdVelocityCommandCfg):
    class_type: type = GaitVelocityCommand
    forward_fraction: float = 0.0
    lateral_fraction: float = 0.0
    yaw_fraction: float = 0.0
