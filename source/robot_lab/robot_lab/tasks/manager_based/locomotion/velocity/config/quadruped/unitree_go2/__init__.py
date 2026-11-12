# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import agents

for experiment, cfg_name in (
    ("OldGainsDelay", "UnitreeGo2FlatOldGainsDelayEnvCfg"),
    ("OldKdDelay", "UnitreeGo2FlatOldKdDelayEnvCfg"),
    ("ResetDelay", "UnitreeGo2FlatResetDelayEnvCfg"),
    ("ResetLinearDelay", "UnitreeGo2FlatResetLinearDelayEnvCfg"),
):
    gym.register(
        id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-{experiment}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.gait_delay_env_cfg:{cfg_name}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg",
        },
    )

for experiment, cfg_name in (
    ("Delay", "UnitreeGo2FlatDelayEnvCfg"),
    ("ClearanceDelay", "UnitreeGo2FlatClearanceDelayEnvCfg"),
    ("DurationDelay", "UnitreeGo2FlatDurationDelayEnvCfg"),
):
    gym.register(
        id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-{experiment}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.gait_delay_env_cfg:{cfg_name}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatPPORunnerCfg",
        },
    )

##
# Register Gym environments.
##

gym.register(
    id="RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:UnitreeGo2FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_flat_ppo_cfg.yaml",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:UnitreeGo2FlatTrainerCfg",
    },
)

gym.register(
    id="RobotLab-Isaac-Velocity-Rough-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:UnitreeGo2RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2RoughPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:UnitreeGo2RoughTrainerCfg",
    },
)

for experiment, cfg_name in (("MjlabStyle", "UnitreeGo2MjlabStyleEnvCfg"), ("MjlabRobust", "UnitreeGo2MjlabRobustEnvCfg")):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-{experiment}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.mjlab_style_env_cfg:{cfg_name}", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

for child in ("L1", "L2", "L3"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R9{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r9_env_cfg:UnitreeGo2R9{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

for child in ("O1", "O2", "O3"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R10{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r10_env_cfg:UnitreeGo2R10{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

for child in ("B", "C"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R11{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r11_env_cfg:UnitreeGo2R11{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
