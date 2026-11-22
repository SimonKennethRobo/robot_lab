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

# vel-pose-track v3: Go2 + ARX X5 body-pose locomotion on the L1 recipe (X1a/X1b/X1c).
for experiment, cfg_name in (
    ("Pose", "UnitreeGo2X5PoseEnvCfg"),
    ("PoseNoArmObs", "UnitreeGo2X5PoseNoArmObsEnvCfg"),
    ("PoseDefaultRef", "UnitreeGo2X5PoseDefaultRefEnvCfg"),
):
    gym.register(
        id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2X5-{experiment}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.x5_pose_env_cfg:{cfg_name}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2X5PosePPORunnerCfg",
        },
    )

for child in ("X2a", "X2b", "X2c"):
    gym.register(
        id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2X5-Pose{child}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.x5_pose_env_cfg:UnitreeGo2X5Pose{child}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2X5PosePPORunnerCfg",
        },
    )
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R10{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r10_env_cfg:UnitreeGo2R10{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

for child in ("B", "C"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R11{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r11_env_cfg:UnitreeGo2R11{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

for child in ("GA", "GB", "GC"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R12{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r12_gait_env_cfg:UnitreeGo2R12{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

for child in ("A", "C"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R14{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r14_env_cfg:UnitreeGo2R14{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

for child in ("A", "B"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R15{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r15_env_cfg:UnitreeGo2R15{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

for child in ("A", "B"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R16{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r16_env_cfg:UnitreeGo2R16{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

gym.register(id="RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R17A-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r17_env_cfg:UnitreeGo2R17AEnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
gym.register(id="RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R17B-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r17_env_cfg:UnitreeGo2R17BEnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
for child in ("A", "B"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R19{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r19_env_cfg:UnitreeGo2R19{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
gym.register(id="RobotLab-Isaac-Velocity-Flat-Unitree-Go2-Loco-R19-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r19_env_cfg:UnitreeGo2LocoR19EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2LocoR19PPORunnerCfg"})
for child in ("A", "B", "C"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R23{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r23_env_cfg:UnitreeGo2R23{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
for child in ("A", "B", "C"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R24{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r24_env_cfg:UnitreeGo2R24{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
for child in ("A", "B", "C"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R25{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r25_env_cfg:UnitreeGo2R25{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
for child in ("A", "B"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R26{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r26_env_cfg:UnitreeGo2R26{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
gym.register(id="RobotLab-Isaac-Velocity-Flat-Unitree-Go2X5-PoseX2aNoTilt-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.x9_env_cfg:UnitreeGo2X5PoseX2aNoTiltEnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2X5PosePPORunnerCfg"})
for child in ("A", "B"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R27{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r27_env_cfg:UnitreeGo2R27{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
gym.register(id="RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R32A-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r32_env_cfg:UnitreeGo2R32AEnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
for child in ("A", "B"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R41{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r40_env_cfg:UnitreeGo2R41{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
for child in ("A", "B"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R40{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r40_env_cfg:UnitreeGo2R40{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
for child in ("W", "WW"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R45{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r45_env_cfg:UnitreeGo2R45{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})
for child in ("OT", "OA", "TCU", "RA", "RAC"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R47{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r47_env_cfg:UnitreeGo2R47{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:" + ("UnitreeGo2FlatPPORunnerCfg" if child in ("OT", "OA") else "UnitreeGo2FlatNormalizedPPORunnerCfg")})

# R48 (experiments/GO2/20261120_r48_tcu_scratch_and_clip, D-114): OP/PG/DC/SCT/SAR on TCU; normalized runner as TCU
for child in ("OP", "PG", "DC", "SCT", "SAR"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R48{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r48_env_cfg:UnitreeGo2R48{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

# R49 (experiments/GO2/20261121_r49_scratch_speed, D-119/D-120): CLL/PG/AR/ALL on the R48 SCT base; normalized runner as TCU
for child in ("CLL", "PG", "AR", "ALL"):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2-R49{child}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.r49_env_cfg:UnitreeGo2R49{child}EnvCfg", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatNormalizedPPORunnerCfg"})

# X13 (experiments/GO2/20261122_x13_go2x5_rc2_base, D-126/D-127): RC-2 ingredients on the Go2-X5 recipe; X runner as every X task
for task_name, cfg_name in (("PoseX2aNoTiltUp", "UnitreeGo2X5PoseX2aNoTiltUpEnvCfg"), ("PoseX2aNoTiltCT", "UnitreeGo2X5PoseX2aNoTiltCTEnvCfg"), ("PoseX2aNoTiltSP", "UnitreeGo2X5PoseX2aNoTiltSPEnvCfg"),
                            ("PoseX2aNoTiltLV", "UnitreeGo2X5PoseX2aNoTiltLVEnvCfg"), ("PoseX2aNoTiltEW", "UnitreeGo2X5PoseX2aNoTiltEWEnvCfg"), ("PoseRC2", "UnitreeGo2X5PoseRC2EnvCfg")):
    gym.register(id=f"RobotLab-Isaac-Velocity-Flat-Unitree-Go2X5-{task_name}-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}.x13_env_cfg:{cfg_name}", "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2X5PosePPORunnerCfg"})
