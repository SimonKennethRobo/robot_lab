"""R49 action-clip curriculum (D-119/D-120): the rsl_rl wrapper clamps actions to +-clip_actions before env.step, so the clamp covers the
joint target and the last_action observation. This module gates that clamp on a curriculum switch.

ActionClipSwitch (curriculum term): sets env._r49_clip_on False at construction and True once common_step_counter > num_steps
(60 000 env steps = iteration 2500 at 24 steps per iteration; override `env.curriculum.action_clip.params.num_steps` for probes).
install_wrapper_gate(): patches RslRlVecEnvWrapper.step so that, for an env that carries the flag and has it still False, the wrapper's
clip is skipped; envs without the flag (every other task) and flag True clamp exactly as before. The clip value itself stays
`agent.clip_actions` (10), so the agent config, exporter and check_run see +-10.
"""
from isaaclab.managers import ManagerTermBase


class ActionClipSwitch(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        env._r49_clip_on = False

    def reset(self, env_ids=None):
        return None

    def __call__(self, env, env_ids, num_steps):
        if env.common_step_counter > num_steps:
            env._r49_clip_on = True
        return 1.0 if env._r49_clip_on else 0.0


def install_wrapper_gate():
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    if getattr(RslRlVecEnvWrapper.step, "_r49_gated", False):
        return
    original = RslRlVecEnvWrapper.step

    def step(self, actions):
        if getattr(self.unwrapped, "_r49_clip_on", None) is False and self.clip_actions is not None:
            clip = self.clip_actions
            self.clip_actions = None
            try:
                return original(self, actions)
            finally:
                self.clip_actions = clip
        return original(self, actions)

    step._r49_gated = True
    RslRlVecEnvWrapper.step = step
