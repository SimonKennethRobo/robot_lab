# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class UnitreeGo2RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "unitree_go2_rough"
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class UnitreeGo2FlatPPORunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 5000
        self.experiment_name = "unitree_go2_flat"


@configclass
class UnitreeGo2FlatNormalizedPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """R5 keeps the original PPO recipe and normalizes both observation groups."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.obs_normalization = True
        self.critic.obs_normalization = True


@configclass
class UnitreeGo2X5PosePPORunnerCfg(UnitreeGo2FlatNormalizedPPORunnerCfg):
    """vel-pose-track v3: L1 PPO unchanged; longer budget (compare at 5000 and 8000)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 8000
        self.experiment_name = "unitree_go2_x5_pose"


@configclass
class UnitreeGo2LocoR19PPORunnerCfg(UnitreeGo2FlatNormalizedPPORunnerCfg):
    """loco-r19: normalized PPO at the formal loco budget of 2500 updates (D-043)."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 2500
